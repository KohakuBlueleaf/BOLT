"""The global algorithm of the cell contract. It knows the cells' boxes (where a boundary is, which cell lies
across a face), the camera, and the one lamp cell; it carries rays between boundaries (the hand-over is the
identity: a ray leaving cell c through face f is the ray entering the neighbour through the same face) and calls
cell queries. It never touches a primitive (bolt.guard's guard counts every access made outside a cell's own code).

Renderers:
  render_k4  K4 traced: cells answer trace / sample / connect / transmit; the global keeps each path's label
             (number of smoothing events so far, sharp vertices since the last one) and does NEE through connect.
             label='reset': the label is reset at every boundary crossing (the per-cell partition; a case built to
             break K4). chain=False: emitter hits after a smoothing event are never counted (NEE only; a case built
             to break completeness).
  render_k1  K1: cells answer walk (the whole interior walk); no NEE. stored={cell index: StoredCell} replaces
             some cells by a field-form-only cell (K5) for the hybrid.
  render_k3  K3: cells answer first (first event); the global algorithm scatters, using the event record.
"""

import math

import torch

from bolt import toy_room
from bolt.cells import BLOCKED, DEAD, DONE, EMIT, EVENT, EXIT, HANDLE, RayCell
from bolt.geometry import cos_hemisphere, dot, reflect, uniform_sphere
from bolt.guard import DT, EPS, G
from bolt.path_tracer import _dielectric, camera, stats


class World:
    def __init__(self, cells, N):
        self.keys = sorted(cells, key=lambda k: (k[2], k[1], k[0]))
        self.idx = {k: i for i, k in enumerate(self.keys)}
        self.cells = [cells[k] for k in self.keys]
        nb = torch.full((len(self.keys), 6), -1, dtype=torch.long)
        for i, k in enumerate(self.keys):
            for f in range(6):
                a, hi = f // 2, f % 2
                kk = list(k)
                kk[a] += 1 if hi else -1
                if tuple(kk) in self.idx:
                    nb[i, f] = self.idx[tuple(kk)]
        self.nb = nb.to(G.dev)
        self.lamp = [
            i for i, c in enumerate(self.cells) if getattr(c, "has_emitter", False)
        ][0]
        self.lo = torch.stack([c.lo for c in self.cells])
        self.hi = torch.stack([c.hi for c in self.cells])

    def locate(self, p):
        inside = ((p[:, None] >= self.lo[None]) & (p[:, None] < self.hi[None])).all(2)
        return torch.argmax(inside.to(torch.int8), 1)

    def drop(self, hg):
        for c in self.cells:
            if hasattr(c, "drop"):
                c.drop(hg)


def _acc(npx):
    z = lambda *s: torch.zeros(s, device=G.dev, dtype=DT)  # noqa: E731
    return z(npx, 4, 3), z(npx, 4, 3), z(npx, 3)


def nee_k4(world, cell, hid, hg, gen):
    """One lamp sample for each handle: (value rgb, crossed: the connection crossed at least one boundary)."""
    n = len(hid)
    L = world.cells[world.lamp]
    q, qid = L.emitter_sample(n, gen)
    val = torch.zeros((n, 3), device=G.dev, dtype=DT)
    st = torch.full((n,), BLOCKED, device=G.dev, dtype=torch.long)
    o = torch.zeros((n, 3), device=G.dev, dtype=DT)
    d = torch.zeros_like(o)
    w = torch.zeros_like(o)
    face = torch.zeros(n, device=G.dev, dtype=torch.long)
    for ci in torch.unique(cell).tolist():
        s = torch.nonzero(cell == ci)[:, 0]
        r = world.cells[ci].connect(hg, hid[s], q[s])
        st[s], o[s], d[s], w[s], face[s] = r.status, r.o, r.d, r.w, r.face
    dn = torch.nonzero(st == DONE)[:, 0]
    if len(dn):
        val[dn] = w[dn] * L.emit_toward(qid[dn], d[dn])
    ex = torch.nonzero(st == EXIT)[:, 0]
    cur = world.nb[cell[ex], face[ex]]
    oo, dd, ww, qq = o[ex], d[ex], w[ex], qid[ex]
    act = torch.arange(len(ex), device=G.dev)
    for _ in range(64):
        keep = cur >= 0
        act, cur, oo, dd, ww, qq = (
            act[keep],
            cur[keep],
            oo[keep],
            dd[keep],
            ww[keep],
            qq[keep],
        )
        if len(act) == 0:
            break
        G.add("handover_shadow", len(act))
        fin = cur == world.lamp
        f = torch.nonzero(fin)[:, 0]
        if len(f):
            val[ex[act[f]]] = ww[f] * L.receive(oo[f], dd[f], qq[f])
        go = torch.nonzero(~fin)[:, 0]
        act, cur, oo, dd, ww, qq = act[go], cur[go], oo[go], dd[go], ww[go], qq[go]
        nxt = torch.full_like(cur, -1)
        for ci in torch.unique(cur).tolist():
            s = torch.nonzero(cur == ci)[:, 0]
            ok, tr, o2, f2 = world.cells[ci].transmit(oo[s], dd[s])
            ww[s] = ww[s] * tr[:, None]
            oo[s] = o2
            nxt[s] = torch.where(ok, world.nb[ci, f2], torch.full_like(f2, -1))
        cur = nxt
    crossed = torch.zeros(n, dtype=torch.bool, device=G.dev)
    crossed[ex] = True
    return val, crossed


def render_k4(
    world, cam, spp, seed=0, label="global", chain=True, batch_paths=1 << 19, max_it=800
):
    npx = cam["w"] * cam["h"]
    gen = torch.Generator(device=G.dev)
    gen.manual_seed(seed)
    S, Q, Qt = _acc(npx)
    Xc = torch.zeros((npx, 3), device=G.dev, dtype=DT)
    k = max(1, batch_paths // npx)
    done = 0
    while done < spp:
        kk = min(k, spp - done)
        pix = torch.arange(npx, device=G.dev).repeat(kk)
        n = len(pix)
        o, d = camera(cam, pix, gen)
        cell = world.locate(o)
        thr = torch.ones((n, 3), device=G.dev, dtype=DT)
        ns = torch.zeros(n, device=G.dev, dtype=torch.long)
        sh = torch.zeros_like(ns)
        nl = torch.zeros_like(
            ns
        )  # smoothing events since entering the current cell (label='reset')
        mode = torch.zeros_like(ns)
        hid = torch.zeros_like(ns)
        idx = torch.arange(n, device=G.dev)
        acc = torch.zeros((n, 4, 3), device=G.dev, dtype=DT)
        xc = torch.zeros((n, 3), device=G.dev, dtype=DT)
        for it in range(max_it):
            if len(idx) == 0:
                break
            m = len(idx)
            st = torch.full((m,), DEAD, device=G.dev, dtype=torch.long)
            ro, rd, rw, re = (
                torch.zeros((m, 3), device=G.dev, dtype=DT) for _ in range(4)
            )
            rf, rn, rh = (
                torch.zeros(m, device=G.dev, dtype=torch.long) for _ in range(3)
            )
            for ci in torch.unique(cell).tolist():
                c = world.cells[ci]
                for md in (0, 1):
                    s = torch.nonzero((cell == ci) & (mode == md))[:, 0]
                    if len(s) == 0:
                        continue
                    r = (
                        c.trace(o[s], d[s], gen, it)
                        if md == 0
                        else c.sample(it - 1, hid[s], gen, it)
                    )
                    st[s], ro[s], rd[s], rw[s], re[s], rf[s], rn[s], rh[s] = (
                        r.status,
                        r.o,
                        r.d,
                        r.w,
                        r.emis,
                        r.face,
                        r.nsh,
                        r.hid,
                    )
            smp = mode == 1
            ns = ns + smp.long()
            nl = nl + smp.long()
            sh = torch.where(smp, torch.zeros_like(sh), sh) + rn
            thr_b = thr
            thr = thr * rw
            cls = ns.clamp(max=3)
            e = st == EMIT
            if label == "global":
                cnt = e & ((ns == 0) | ((sh >= 1) & chain))
            else:
                cnt = e & ((nl == 0) | ((sh >= 1) & chain))
            r_ = torch.nonzero(cnt)[:, 0]
            if len(r_):
                acc[idx[r_], cls[r_]] += thr_b[r_] * re[r_]
            hnd = torch.nonzero(st == HANDLE)[:, 0]
            if len(hnd):
                v, crossed = nee_k4(world, cell[hnd], rh[hnd], it, gen)
                v = thr[hnd] * v
                acc[idx[hnd], (ns[hnd] + 1).clamp(max=3)] += v
                xc[idx[hnd[crossed]]] += v[crossed]
            ex = st == EXIT
            newc = torch.where(ex, world.nb[cell, rf.clamp(min=0)], cell)
            G.add("handover", int(ex.sum()))
            keep = (ex & (newc >= 0)) | (st == HANDLE)
            if label == "reset":
                nl = torch.where(ex, torch.zeros_like(nl), nl)
            o = torch.where(ex[:, None], ro, o)
            d = torch.where(ex[:, None], rd, d)
            mode = torch.where(
                st == HANDLE, torch.ones_like(mode), torch.zeros_like(mode)
            )
            hid = torch.where(st == HANDLE, rh, hid)
            if it >= 8:
                qv = thr.max(1).values.clamp(max=1.0)
                surv = torch.rand(m, device=G.dev, dtype=DT, generator=gen) < qv
                thr = thr / qv.clamp(min=1e-12)[:, None]
                keep &= surv
            idx, cell, o, d, thr, ns, sh, nl, mode, hid = (
                x[keep] for x in (idx, newc, o, d, thr, ns, sh, nl, mode, hid)
            )
            world.drop(it - 1)
        world.drop(it)
        S.index_add_(0, pix, acc)
        Q.index_add_(0, pix, acc * acc)
        tot = acc.sum(1)
        Qt.index_add_(0, pix, tot * tot)
        Xc.index_add_(0, pix, xc)
        done += kk
    return stats(S, Q, Qt, spp, extra=dict(cross=Xc / spp))


def render_k1(world, cam, spp, seed=0, stored=None, batch_paths=1 << 19, max_it=800):
    stored = stored or {}
    npx = cam["w"] * cam["h"]
    gen = torch.Generator(device=G.dev)
    gen.manual_seed(seed)
    S, Q, Qt = _acc(npx)
    k = max(1, batch_paths // npx)
    done = 0
    while done < spp:
        kk = min(k, spp - done)
        pix = torch.arange(npx, device=G.dev).repeat(kk)
        n = len(pix)
        o, d = camera(cam, pix, gen)
        cell = world.locate(o)
        fin = torch.full((n,), -1, device=G.dev, dtype=torch.long)
        thr = torch.ones((n, 3), device=G.dev, dtype=DT)
        idx = torch.arange(n, device=G.dev)
        acc = torch.zeros((n, 3), device=G.dev, dtype=DT)
        for it in range(max_it):
            if len(idx) == 0:
                break
            m = len(idx)
            st = torch.full((m,), DEAD, device=G.dev, dtype=torch.long)
            ro, rd, rw, re = (
                torch.zeros((m, 3), device=G.dev, dtype=DT) for _ in range(4)
            )
            rf = torch.zeros(m, device=G.dev, dtype=torch.long)
            for ci in torch.unique(cell).tolist():
                s = torch.nonzero(cell == ci)[:, 0]
                c = stored.get(ci, world.cells[ci])
                r = c.walk(o[s], d[s], gen, face_in=fin[s])
                st[s], ro[s], rd[s], rw[s], re[s], rf[s] = (
                    r.status,
                    r.o,
                    r.d,
                    r.w,
                    r.emis,
                    r.face,
                )
            acc[idx] += thr * re
            thr = thr * rw
            ex = st == EXIT
            newc = torch.where(ex, world.nb[cell, rf.clamp(min=0)], cell)
            G.add("handover", int(ex.sum()))
            keep = ex & (newc >= 0)
            if it >= 8:
                qv = thr.max(1).values.clamp(max=1.0)
                surv = torch.rand(m, device=G.dev, dtype=DT, generator=gen) < qv
                thr = thr / qv.clamp(min=1e-12)[:, None]
                keep &= surv
            fin = rf ^ 1
            idx, cell, o, d, thr, fin = (
                idx[keep],
                newc[keep],
                ro[keep],
                rd[keep],
                thr[keep],
                fin[keep],
            )
        S[:, 0].index_add_(0, pix, acc)
        Q[:, 0].index_add_(0, pix, acc * acc)
        Qt.index_add_(0, pix, acc * acc)
        done += kk
    return stats(S, Q, Qt, spp)


def _shadow_k3(world, cell, p, q, gen):
    """K3's shadow test: first-event queries along p -> q through the cells (a fog collision blocks: an unbiased
    transmittance estimate). Returns visible (bool), direction."""
    L = q - p
    dist = L.norm(dim=1)
    wl = L / dist[:, None]
    n = len(p)
    vis = torch.zeros(n, dtype=torch.bool, device=G.dev)
    act = torch.arange(n, device=G.dev)
    o, rem, cur = p + EPS * wl, dist - EPS, cell.clone()
    for _ in range(64):
        if len(act) == 0:
            break
        nxt_keep = torch.zeros(len(act), dtype=torch.bool, device=G.dev)
        nxt_cur = cur.clone()
        for ci in torch.unique(cur).tolist():
            s = torch.nonzero(cur == ci)[:, 0]
            rec = world.cells[ci].first(o[s], wl[act[s]], gen, tmax=rem[s] * (1 - 1e-9))
            ev = rec["status"] == EVENT
            reach = (~ev) & (rec["t"] >= rem[s] * (1 - 1e-9))
            vis[act[s[reach]]] = True
            go = (~ev) & (~reach)
            g = s[go]
            used = (rec["o_exit"][go] - o[g]).norm(dim=1)
            o[g] = rec["o_exit"][go]
            rem[g] = rem[g] - used
            nxt_cur[g] = world.nb[ci, rec["face"][go]]
            nxt_keep[g] = True
        cur = nxt_cur
        nxt_keep &= cur >= 0
        act, o, rem, cur = act[nxt_keep], o[nxt_keep], rem[nxt_keep], cur[nxt_keep]
    return vis, wl, dist


def render_k3(world, cam, spp, seed=0, batch_paths=1 << 19, max_it=1200):
    """K3: the global algorithm scatters at each event record a cell hands it (and so reads the material, the
    point and the normal: counted as outside content accesses, one per record)."""
    npx = cam["w"] * cam["h"]
    gen = torch.Generator(device=G.dev)
    gen.manual_seed(seed)
    S, Q, Qt = _acc(npx)
    L = world.cells[world.lamp]
    k = max(1, batch_paths // npx)
    done = 0
    while done < spp:
        kk = min(k, spp - done)
        pix = torch.arange(npx, device=G.dev).repeat(kk)
        n = len(pix)
        o, d = camera(cam, pix, gen)
        cell = world.locate(o)
        thr = torch.ones((n, 3), device=G.dev, dtype=DT)
        ns = torch.zeros(n, device=G.dev, dtype=torch.long)
        sh = torch.zeros_like(ns)
        idx = torch.arange(n, device=G.dev)
        acc = torch.zeros((n, 4, 3), device=G.dev, dtype=DT)
        for it in range(max_it):
            if len(idx) == 0:
                break
            m = len(idx)
            rec = {}
            for ci in torch.unique(cell).tolist():
                s = torch.nonzero(cell == ci)[:, 0]
                r = world.cells[ci].first(o[s], d[s], gen)
                for kname, v in r.items():
                    if kname not in rec:
                        rec[kname] = torch.zeros(
                            (m,) + v.shape[1:], device=G.dev, dtype=v.dtype
                        )
                    rec[kname][s] = v
            ev = rec["status"] == EVENT
            G.outside += int(
                ev.sum()
            )  # the event record (point, normal, material) is read by global code
            G.add("k3_event_records", int(ev.sum()))
            p, ng, kind, alb, ior, Le, fog = (
                rec["p"],
                rec["n"],
                rec["kind"],
                rec["alb"],
                rec["ior"],
                rec["Le"],
                rec["fog"],
            )
            keep = torch.zeros(m, dtype=torch.bool, device=G.dev)
            new_o, new_d, new_c = o.clone(), d.clone(), cell.clone()
            ex = ~ev
            newc = world.nb[cell, rec["face"]]
            keep |= ex & (newc >= 0)
            new_o = torch.where(ex[:, None], rec["o_exit"], new_o)
            new_c = torch.where(ex, newc, new_c)
            cls = ns.clamp(max=3)
            em = ev & (kind == 3) & (dot(d, ng) < 0)
            cnt = em & ((ns == 0) | (sh >= 1))
            r_ = torch.nonzero(cnt)[:, 0]
            if len(r_):
                acc[idx[r_], cls[r_]] += thr[r_] * Le[r_]
            smooth = ev & (fog | (kind == 0))
            r_ = torch.nonzero(smooth)[:, 0]
            if len(r_):
                isf = fog[r_]
                nsr = torch.where((dot(d[r_], ng[r_]) < 0)[:, None], ng[r_], -ng[r_])
                q, qid = L.emitter_sample(len(r_), gen)
                vis, wl, dist = _shadow_k3(world, cell[r_], p[r_], q, gen)
                cp = torch.where(isf, torch.ones_like(dist), dot(nsr, wl).clamp(min=0))
                f = torch.where(
                    isf[:, None], alb[r_] / (4 * math.pi), alb[r_] / math.pi
                )
                val = f * (cp / dist**2 * vis)[:, None] * L.emit_toward(qid, wl)
                acc[idx[r_], (ns[r_] + 1).clamp(max=3)] += thr[r_] * val
                nd = torch.where(
                    isf[:, None], uniform_sphere(len(r_), gen), cos_hemisphere(nsr, gen)
                )
                new_d[r_] = nd
                new_o[r_] = p[r_] + EPS * nd
                thr[r_] = thr[r_] * alb[r_]
                ns[r_] += 1
                sh[r_] = 0
                keep[r_] = True
            r_ = torch.nonzero(ev & (kind == 1))[:, 0]
            if len(r_):
                new_d[r_] = reflect(d[r_], ng[r_])
                new_o[r_] = p[r_] + EPS * new_d[r_]
                thr[r_] = thr[r_] * alb[r_]
                sh[r_] += 1
                keep[r_] = True
            r_ = torch.nonzero(ev & (kind == 2))[:, 0]
            if len(r_):
                rdd, F, tdd, _ = _dielectric(d[r_], ng[r_], ior[r_])
                u = torch.rand(len(r_), device=G.dev, dtype=DT, generator=gen)
                new_d[r_] = torch.where((u < F)[:, None], rdd, tdd)
                new_o[r_] = p[r_] + EPS * new_d[r_]
                thr[r_] = thr[r_] * alb[r_]
                sh[r_] += 1
                keep[r_] = True
            if it >= 12:
                qv = thr.max(1).values.clamp(max=1.0)
                surv = torch.rand(m, device=G.dev, dtype=DT, generator=gen) < qv
                thr = thr / qv.clamp(min=1e-12)[:, None]
                keep &= surv
            idx, cell, o, d, thr, ns, sh = (
                x[keep] for x in (idx, new_c, new_o, new_d, thr, ns, sh)
            )
        S.index_add_(0, pix, acc)
        Q.index_add_(0, pix, acc * acc)
        tot = acc.sum(1)
        Qt.index_add_(0, pix, tot * tot)
        done += kk
    return stats(S, Q, Qt, spp)


def make_world(sc):
    """The scene's cells (RayCell from each cell's own content) and the global algorithm over them."""
    cells = {}
    for key, c in toy_room.cell_contents(sc).items():
        cells[key] = RayCell(
            key,
            c["lo"],
            c["hi"],
            c["prims"],
            fog=toy_room.FOG if c["fog"] else None,
            lamp=c["lamp"],
        )
    return World(cells, toy_room.N)
