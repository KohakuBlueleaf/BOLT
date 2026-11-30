"""Cells that answer the contract's queries from their own content. Nothing outside this file's cell code ever
touches a cell's primitives (the guard in bolt.guard counts any access made outside the owner's code).

A ray query returns a Res per ray:
  status EXIT    the ray leaves the cell: exit point (on the face), direction, face, weight w (rgb)
         HANDLE  the ray's sharp branches met a SMOOTHING event (diffuse surface, fog scattering): an opaque
                 handle id (generation, index) and the weight w up to it; the event itself stays in the cell
         EMIT    the ray's sharp branches met an emitter's front: emission emis = w Le (the path ends: black)
         DEAD    absorbed (an emitter's back, Russian roulette)
  nsh: the number of sharp vertices (mirror, dielectric) the ray went through inside this query.

Queries (K4 = the recommended contract; K1 and K3 are other candidates built from the same content):
  trace(o, d, gen)          K4: follow sharp branches (one sampled branch a vertex, weight = branch weight /
                            probability) to EXIT / HANDLE / EMIT / DEAD. o on the boundary, or inside (camera).
  sample(hg, hid, gen)      K4: from a handle, sample the smoothing event's continuation (cosine / phase), then as
                            trace.
  connect(hg, hid, q)       K4: from a handle toward an external point q (a lamp sample): BSDF x cos / dist^2,
                            visibility and fog transmittance inside this cell; EXIT ray toward q, DONE (q inside
                            this cell, reached), or BLOCKED.
  transmit(o, d)            K4: the straight-passage branch only (shadow rays): transmittance to the exit, or 0.
  emitter_sample(n), emit_toward(qid, d), receive(o, d, qid)   the lamp cell's (Q4).
  walk(o, d, gen)           K1: the WHOLE interior walk (sharp and smoothing events sampled inside), emission
                            collected: EXIT with w and emis, or DEAD with emis.
  first(o, d, tmax, gen)    K3: the first event only: EXIT, or an event record (point, normal, material) handed to
                            the global algorithm."""

import math

import torch

from bolt.geometry import (
    box_exit,
    cos_hemisphere,
    dot,
    nearest,
    reflect,
    uniform_sphere,
)
from bolt.guard import DT, EPS, INF, G, enter
from bolt.keyed_random import DIEL, DIR, FLIGHT, NEE, KeyRNG, cell_id, keyed, urand
from bolt.path_tracer import _dielectric, material_table

EXIT, HANDLE, EMIT, DEAD, DONE, BLOCKED, EVENT = 0, 1, 2, 3, 4, 5, 6


class Res:
    def __init__(self, n):
        z3 = lambda: torch.zeros((n, 3), device=G.dev, dtype=DT)  # noqa: E731
        self.status = torch.full((n,), DEAD, device=G.dev, dtype=torch.long)
        self.o, self.d, self.w, self.emis = z3(), z3(), z3(), z3()
        self.face = torch.full((n,), -1, device=G.dev, dtype=torch.long)
        self.nsh = torch.zeros(n, device=G.dev, dtype=torch.long)
        self.hid = torch.full((n,), -1, device=G.dev, dtype=torch.long)


def snap(p, face, lo, hi):
    a = face // 2
    val = torch.where(face % 2 == 1, hi[a], lo[a])
    p = p.clone()
    p[torch.arange(len(p), device=G.dev), a] = val
    return p


class RayCell:
    def __init__(self, key, lo, hi, prims, fog=None, lamp=None):
        self.key = key
        self.lo, self.hi = torch.tensor(lo, device=G.dev, dtype=DT), torch.tensor(
            hi, device=G.dev, dtype=DT
        )
        self.prims, self.lamp, self.fog = list(prims), lamp, fog
        self.occl = [p for p in self.prims if p is not lamp]
        self.has_emitter = lamp is not None
        if self.prims:
            self.kind, self.alb, self.ior, self.Le = material_table(self.prims)
        if fog:
            self.sig_t = fog["sigma_s"] + fog["sigma_a"]
            self.alb_fog = fog["sigma_s"] / self.sig_t
        self.handles = {}
        self.qstore = None
        self.identity = (
            not self.prims and not fog
        )  # its ray form is free passage (an 'empty' cell)

    # ------------------------------------------------------------------ internals (cell code only)
    def _nearest(self, o, d, prims=None):
        prims = self.prims if prims is None else prims
        if not prims:
            n = len(o)
            return (torch.full((n,), INF, device=G.dev, dtype=DT), torch.full((n,), -1, device=G.dev, dtype=torch.long),
                    torch.zeros((n, 3), device=G.dev, dtype=DT))  # fmt: skip
        return nearest(prims, o, d)

    def _flight(self, o, d, tmax, gen, rows=None, cn=None):
        if not self.fog:
            return torch.full((len(o),), INF, device=G.dev, dtype=DT)
        if keyed(gen):
            u = urand(gen, rows, FLIGHT, 1, extra_sh=cn, extra=cell_id(self.key))[:, 0]
        else:
            u = torch.rand(len(o), device=G.dev, dtype=DT, generator=gen)
        tau = -torch.log1p(-u)
        ts = tau / self.sig_t
        return torch.where(ts < tmax, ts, torch.full_like(ts, INF))

    def _store(self, hg, p, ns, fog, alb):
        st = self.handles.setdefault(hg, dict(p=[], n=[], fog=[], alb=[], count=0))
        base = st["count"]
        st["p"].append(p)
        st["n"].append(ns)
        st["fog"].append(fog)
        st["alb"].append(alb)
        st["count"] += len(p)
        st.pop("cat", None)
        return base + torch.arange(len(p), device=G.dev)

    def _get(self, hg, hid):
        st = self.handles[hg]
        if "cat" not in st:
            st["cat"] = {k: torch.cat(st[k]) for k in ("p", "n", "fog", "alb")}
        c = st["cat"]
        return c["p"][hid], c["n"][hid], c["fog"][hid], c["alb"][hid]

    def drop(self, hg):
        self.handles.pop(hg, None)

    def _march(self, o, d, gen, hg, w0=None, max_steps=256, rr_after=32):
        """Follow sharp branches from (o, d) inside the cell (one sampled branch a sharp vertex)."""
        n = len(o)
        R = Res(n)
        act = torch.arange(n, device=G.dev)
        co, cd = o, d
        cw = torch.ones((n, 3), device=G.dev, dtype=DT) if w0 is None else w0.clone()
        cn = torch.zeros(n, device=G.dev, dtype=torch.long)
        for step in range(max_steps):
            if len(act) == 0:
                break
            G.add("seg", len(act))
            t, pi, ng = self._nearest(co, cd)
            te, fe = box_exit(self.lo, self.hi, co, cd)
            ts = self._flight(co, cd, torch.minimum(t, te), gen, rows=act, cn=cn)
            scat = torch.isfinite(ts)
            ex = (~scat) & (te <= t)
            sf = (~scat) & (t < te)
            r = torch.nonzero(ex)[:, 0]
            if len(r):
                a = act[r]
                R.status[a] = EXIT
                R.o[a] = snap(co[r] + te[r, None] * cd[r], fe[r], self.lo, self.hi)
                R.d[a], R.face[a], R.w[a], R.nsh[a] = cd[r], fe[r], cw[r], cn[r]
            r = torch.nonzero(scat)[:, 0]
            if len(r):
                a = act[r]
                p = co[r] + ts[r, None] * cd[r]
                R.status[a], R.w[a], R.nsh[a] = HANDLE, cw[r], cn[r]
                R.hid[a] = self._store(hg, p, torch.zeros_like(p), torch.ones(len(r), device=G.dev, dtype=torch.bool),
                                       torch.full((len(r), 3), self.alb_fog, device=G.dev, dtype=DT))  # fmt: skip
            cont = torch.zeros(len(act), dtype=torch.bool, device=G.dev)
            if sf.any():
                mk = torch.where(
                    sf, self.kind[pi.clamp(min=0)], torch.full_like(pi, -1)
                )
                p_all = co + torch.where(sf, t, torch.zeros_like(t))[:, None] * cd
                em = mk == 3
                front = em & (dot(cd, ng) < 0)
                r = torch.nonzero(front)[:, 0]
                if len(r):
                    a = act[r]
                    R.status[a], R.emis[a], R.w[a], R.nsh[a] = (
                        EMIT,
                        cw[r] * self.Le[pi[r]],
                        cw[r],
                        cn[r],
                    )
                r = torch.nonzero(mk == 0)[:, 0]
                if len(r):
                    a = act[r]
                    ns = torch.where((dot(cd[r], ng[r]) < 0)[:, None], ng[r], -ng[r])
                    R.status[a], R.w[a], R.nsh[a] = HANDLE, cw[r], cn[r]
                    R.hid[a] = self._store(hg, p_all[r], ns, torch.zeros(len(r), device=G.dev, dtype=torch.bool),
                                           self.alb[pi[r]])  # fmt: skip
                nd = cd.clone()
                r = torch.nonzero(mk == 1)[:, 0]
                if len(r):
                    nd[r] = reflect(cd[r], ng[r])
                    cw[r] = cw[r] * self.alb[pi[r]]
                    cont[r] = True
                r = torch.nonzero(mk == 2)[:, 0]
                if len(r):
                    rd, F, td, _ = _dielectric(cd[r], ng[r], self.ior[pi[r]])
                    if keyed(gen):
                        u = urand(gen, act[r], DIEL, 1, extra_sh=cn[r])[:, 0]
                    else:
                        u = torch.rand(len(r), device=G.dev, dtype=DT, generator=gen)
                    nd[r] = torch.where((u < F)[:, None], rd, td)
                    cw[r] = cw[r] * self.alb[pi[r]]
                    cont[r] = True
                cn = cn + cont.long()
                if step >= rr_after and not keyed(gen):
                    qv = cw.max(1).values.clamp(max=1.0)
                    surv = (
                        torch.rand(len(qv), device=G.dev, dtype=DT, generator=gen) < qv
                    )
                    cw = cw / qv.clamp(min=1e-12)[:, None]
                    cont &= surv
                act, co, cd, cw, cn = (
                    act[cont],
                    p_all[cont] + EPS * nd[cont],
                    nd[cont],
                    cw[cont],
                    cn[cont],
                )
            else:
                break
        G.add("cell_steps", 0)
        return R

    # ------------------------------------------------------------------ K4 queries
    def trace(self, o, d, gen, hg):
        with enter(self.key):
            G.add("q_trace", len(o))
            return self._march(o, d, gen, hg)

    def sample(self, hg_src, hid, gen, hg):
        with enter(self.key):
            G.add("q_sample", len(hid))
            p, ns, fog, alb = self._get(hg_src, hid)
            U = None
            if keyed(
                gen
            ):  # the continuation is keyed by the event's own counts; after it: ns + 1, no sharp event
                U = urand(gen, len(p), DIR, 2)
                gen = KeyRNG(gen.pid, gen.ns + 1, torch.zeros_like(gen.sh))
            nd = torch.where(fog[:, None], uniform_sphere(len(p), gen, u=U), cos_hemisphere(torch.where(fog[:, None], torch.tensor(
                [0.0, 1.0, 0.0], device=G.dev, dtype=DT).expand_as(ns), ns), gen, u=U))  # fmt: skip
            return self._march(p + EPS * nd, nd, gen, hg, w0=alb)

    def connect(self, hg_src, hid, q):
        with enter(self.key):
            G.add("q_connect", len(hid))
            p, ns, fog, alb = self._get(hg_src, hid)
            L = q - p
            dist = L.norm(dim=1)
            wl = L / dist[:, None]
            cp = torch.where(fog, torch.ones_like(dist), dot(ns, wl).clamp(min=0))
            f = torch.where(fog[:, None], alb / (4 * math.pi), alb / math.pi)
            w = f * (cp / (dist * dist))[:, None]
            o = p + EPS * wl
            te, fe = box_exit(self.lo, self.hi, o, wl)
            seg = torch.minimum(te, dist - EPS)
            t, _, _ = self._nearest(o, wl, self.occl)
            ok = (cp > 0) & (t >= seg * (1 - 1e-9))
            if self.fog:
                w = w * torch.exp(-self.sig_t * seg)[:, None]
            R = Res(len(p))
            inside = dist - EPS <= te
            R.status = torch.where(ok, torch.where(inside, DONE, EXIT), BLOCKED)
            R.o = snap(o + te[:, None] * wl, fe, self.lo, self.hi)
            R.d, R.face, R.w = wl, fe, w * ok[:, None]
            return R

    def transmit(self, o, d):
        with enter(self.key):
            G.add("q_transmit", len(o))
            te, fe = box_exit(self.lo, self.hi, o, d)
            t, _, _ = self._nearest(o, d, self.occl if self.occl else [])
            ok = t >= te
            tr = torch.exp(-self.sig_t * te) if self.fog else torch.ones_like(te)
            return ok, tr * ok, snap(o + te[:, None] * d, fe, self.lo, self.hi), fe

    # ------------------------------------------------------------------ the lamp (Q4)
    def emitter_sample(self, n, gen):
        with enter(self.key):
            G.add("q_emitter", n)
            lp = self.lamp
            u = urand(gen, n, NEE, 2)
            q = lp.c + u[:, :1] * lp.e1 + u[:, 1:] * lp.e2
            self.qstore = q
            return q, torch.arange(n, device=G.dev)

    def emit_rays(self, n, gen):
        """Lamp-end particles: points on the emitter, cosine-distributed directions, flux per particle (rgb) for n
        particles (the emitter's power / n)."""
        with enter(self.key):
            G.add("q_emit_rays", n)
            lp = self.lamp
            u = torch.rand((n, 2), device=G.dev, dtype=DT, generator=gen)
            q = lp.c + u[:, :1] * lp.e1 + u[:, 1:] * lp.e2
            nn = lp.n.expand(n, 3)
            d = cos_hemisphere(nn, gen)
            w = (lp.mat.Le * (math.pi * lp.area / n)).expand(n, 3).clone()
            return q + EPS * d, d, w

    def emit_toward(self, qid, d):
        """Emitted radiance from lamp sample qid along -d, times |cos_q| / pdf_A (d: direction toward the sample)."""
        with enter(self.key):
            lp = self.lamp
            cq = (-d @ lp.n).clamp(min=0)
            return lp.mat.Le[None] * (cq * lp.area)[:, None]

    def receive(self, o, d, qid):
        with enter(self.key):
            G.add("q_receive", len(o))
            q = self.qstore[qid]
            dist = (q - o).norm(dim=1)
            t, _, _ = self._nearest(o, d, self.occl)
            ok = t >= dist * (1 - 1e-9)
            tr = torch.exp(-self.sig_t * dist) if self.fog else torch.ones_like(dist)
            return self.emit_toward(qid, d) * (ok * tr)[:, None]

    # ------------------------------------------------------------------ K1: the whole interior walk
    def walk(self, o, d, gen, face_in=None, max_events=200, count_scatter=False):
        with enter(self.key):
            G.add("q_walk", len(o))
            n = len(o)
            out = Res(n)
            wacc = torch.ones((n, 3), device=G.dev, dtype=DT)
            act = torch.arange(n, device=G.dev)
            nsc = torch.zeros(n, device=G.dev, dtype=torch.long)
            out.nscat = torch.zeros(n, device=G.dev, dtype=torch.long)
            out.nevent = torch.zeros(n, device=G.dev, dtype=torch.long)
            nev = torch.zeros(n, device=G.dev, dtype=torch.long)
            r = self._march(o, d, gen, "k1")
            for ev in range(max_events):
                st = r.status
                e = st == EMIT
                out.emis[act[e]] += wacc[e] * r.emis[e]
                x = st == EXIT
                ax = act[x]
                out.status[ax], out.o[ax], out.d[ax], out.face[ax] = (
                    EXIT,
                    r.o[x],
                    r.d[x],
                    r.face[x],
                )
                out.w[ax] = wacc[x] * r.w[x]
                nev = nev + r.nsh
                out.nscat[ax] = nsc[x]
                out.nevent[ax] = nev[x] + nsc[x]
                h = st == HANDLE
                if not h.any():
                    break
                wacc = wacc[h] * r.w[h]
                hid = r.hid[h]
                act = act[h]
                nsc = nsc[h] + 1
                nev = nev[h]
                if ev >= 3:
                    qv = wacc.max(1).values.clamp(max=1.0)
                    surv = (
                        torch.rand(len(qv), device=G.dev, dtype=DT, generator=gen) < qv
                    )
                    wacc = wacc[surv] / qv[surv, None]
                    hid, act, nsc, nev = hid[surv], act[surv], nsc[surv], nev[surv]
                p, ns, fog, alb = self._get("k1", hid)
                up = torch.tensor([0.0, 1.0, 0.0], device=G.dev, dtype=DT).expand_as(ns)
                nd = torch.where(
                    fog[:, None],
                    uniform_sphere(len(p), gen),
                    cos_hemisphere(torch.where(fog[:, None], up, ns), gen),
                )
                self.drop("k1")
                r = self._march(p + EPS * nd, nd, gen, "k1", w0=alb)
            self.drop("k1")
            return out

    # ------------------------------------------------------------------ K4: deposit (field mode)
    def deposit(self, hg_src, hid, gen, max_events=200):
        """From a handle reached by never-smoothed light: the smoothed continuation, walked inside this cell (further
        smoothing events inside are sampled here) until it leaves: EXIT ray + weight, or DEAD. The global bins the
        exit into this cell's out-entries (the field's source b). Emission met after smoothing is absorbed light.
        """
        with enter(self.key):
            G.add("q_deposit", len(hid))
            n = len(hid)
            out = Res(n)
            p, ns, fog, alb = self._get(hg_src, hid)
            up = torch.tensor([0.0, 1.0, 0.0], device=G.dev, dtype=DT).expand_as(ns)
            nd = torch.where(
                fog[:, None],
                uniform_sphere(n, gen),
                cos_hemisphere(torch.where(fog[:, None], up, ns), gen),
            )
            wacc = torch.ones((n, 3), device=G.dev, dtype=DT)
            act = torch.arange(n, device=G.dev)
            nsc = torch.ones(n, device=G.dev, dtype=torch.long)
            out.nscat = torch.zeros(n, device=G.dev, dtype=torch.long)
            r = self._march(p + EPS * nd, nd, gen, "dep", w0=alb)
            for ev in range(max_events):
                st = r.status
                x = st == EXIT
                ax = act[x]
                out.status[ax], out.o[ax], out.d[ax], out.face[ax] = (
                    EXIT,
                    r.o[x],
                    r.d[x],
                    r.face[x],
                )
                out.w[ax] = wacc[x] * r.w[x]
                out.nscat[ax] = nsc[x]
                h = st == HANDLE
                if not h.any():
                    break
                wacc, hh, act, nsc = wacc[h] * r.w[h], r.hid[h], act[h], nsc[h] + 1
                if ev >= 3:
                    qv = wacc.max(1).values.clamp(max=1.0)
                    surv = (
                        torch.rand(len(qv), device=G.dev, dtype=DT, generator=gen) < qv
                    )
                    wacc, hh, act, nsc = (
                        wacc[surv] / qv[surv, None],
                        hh[surv],
                        act[surv],
                        nsc[surv],
                    )
                p2, ns2, fog2, alb2 = self._get("dep", hh)
                up2 = up[: len(p2)]
                nd2 = torch.where(
                    fog2[:, None],
                    uniform_sphere(len(p2), gen),
                    cos_hemisphere(torch.where(fog2[:, None], up2, ns2), gen),
                )
                self.drop("dep")
                r = self._march(p2 + EPS * nd2, nd2, gen, "dep", w0=alb2)
            self.drop("dep")
            return out

    # ------------------------------------------------------------------ K3: the first event only
    def first(self, o, d, gen, tmax=None):
        """First event inside the cell before tmax: status EXIT (o, face) or EVENT with a record (point, geometric
        normal, material index into the cell's table, fog flag). The record is handed to the global algorithm.
        """
        with enter(self.key):
            G.add("q_first", len(o))
            t, pi, ng = self._nearest(o, d)
            te, fe = box_exit(self.lo, self.hi, o, d)
            lim = torch.minimum(t, te)
            if tmax is not None:
                lim = torch.minimum(lim, tmax)
            ts = self._flight(o, d, lim, gen)
            scat = torch.isfinite(ts)
            sf = (~scat) & (t < te)
            if tmax is not None:
                sf &= t < tmax
            ev = scat | sf
            tt = torch.where(scat, ts, torch.where(sf, t, te))
            rec = dict(status=torch.where(ev, EVENT, EXIT), t=tt, p=o + tt[:, None] * d, n=ng, fog=scat,
                       kind=torch.where(sf, self.kind[pi.clamp(min=0)] if self.prims else pi, torch.full_like(pi, -1)),
                       alb=torch.where(sf[:, None], self.alb[pi.clamp(min=0)] if self.prims else ng, torch.zeros_like(ng)),
                       ior=torch.where(sf, self.ior[pi.clamp(min=0)] if self.prims else t, torch.ones_like(t)),
                       Le=torch.where(sf[:, None], self.Le[pi.clamp(min=0)] if self.prims else ng, torch.zeros_like(ng)),
                       face=fe, o_exit=snap(o + te[:, None] * d, fe, self.lo, self.hi))  # fmt: skip
            if self.fog:
                rec["alb"] = torch.where(
                    scat[:, None], torch.full_like(rec["alb"], self.alb_fog), rec["alb"]
                )
            return rec
