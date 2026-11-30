"""The global reference path tracer (K0's tracer). It sees every primitive of the scene (one list: the
stand-in for 'one acceleration structure over all triangles') and the fog boxes.

Estimator: BSDF sampling at every vertex; next-event estimation (NEE) to the area lamp at every SMOOTHING vertex
(diffuse surface, fog scattering); an emitter hit is counted only when no smoothing vertex came before it, or when
at least one sharp vertex (mirror, dielectric) lies between the last smoothing vertex and the emitter (the
classical 'specular bounce' rule; NEE covers the straight case). Every path's score is split by its number of
smoothing vertices: class 0, 1, 2, >= 3 (Lambda_0 .. Lambda_>=3 of docs/formulation.md 6.4).

`nee=False`: BSDF sampling only, every emitter hit counted (the pure Neumann-series estimator, (PTEST) of docs/formulation.md).
"""

import math

import torch

from bolt import keyed_random as _kr
from bolt.geometry import (
    box_segment,
    cos_hemisphere,
    dot,
    fresnel,
    nearest,
    normalize,
    reflect,
    uniform_sphere,
)
from bolt.guard import DT, EPS, INF, G

KIND = {"diffuse": 0, "mirror": 1, "dielectric": 2, "emitter": 3}


def camera(cam, pix, gen):
    pos = torch.tensor(cam["pos"], device=G.dev, dtype=DT)
    fwd = normalize(torch.tensor(cam["target"], device=G.dev, dtype=DT) - pos)
    right = normalize(
        torch.cross(fwd, torch.tensor([0.0, 1.0, 0.0], device=G.dev, dtype=DT), dim=0)
    )
    up = torch.cross(right, fwd, dim=0)
    W, H = cam["w"], cam["h"]
    tan = math.tan(math.radians(cam["fov"]) / 2)
    u = _kr.urand(gen, len(pix), _kr.CAM, 2)
    px, py = (pix % W).to(DT), (pix // W).to(DT)
    sx = (2 * (px + u[:, 0]) / W - 1) * tan * W / H
    sy = (1 - 2 * (py + u[:, 1]) / H) * tan
    d = normalize(fwd + sx[:, None] * right + sy[:, None] * up)
    return pos.expand(len(pix), 3).clone(), d


def material_table(prims):
    kind = torch.tensor([KIND[p.mat.kind] for p in prims], device=G.dev)
    alb = torch.stack([p.mat.albedo for p in prims])
    ior = torch.tensor([p.mat.ior for p in prims], device=G.dev, dtype=DT)
    Le = torch.stack([p.mat.Le for p in prims])
    return kind, alb, ior, Le


def fog_flight(boxes, sig_t, o, d, tmax, gen):
    """Free flight through the fog boxes (homogeneous, the same sigma_t): the scattering distance (inf: none
    before tmax). Boxes do not overlap; they are visited in the order the ray enters them.
    """
    n = len(o)
    ts = torch.full((n,), INF, device=G.dev, dtype=DT)
    if not boxes:
        return ts
    segs = [box_segment(torch.tensor(lo, device=G.dev, dtype=DT), torch.tensor(hi, device=G.dev, dtype=DT), o, d, tmax)
            for lo, hi in boxes]  # fmt: skip
    K = _kr
    if K.keyed(
        gen
    ):  # matched mode: one flight per fog box, keyed by the box's cell (memoryless: same law)
        for (lo, hi), (Ls, t0s, _) in zip(boxes, segs):
            key = tuple(int(round(x / 0.5)) for x in lo)
            u = K.urand(gen, n, K.FLIGHT, 1, extra=K.cell_id(key))[:, 0]
            tau = -torch.log1p(-u)
            hit = (Ls > 0) & (tau < sig_t * Ls) & (t0s + tau / sig_t < ts)
            ts = torch.where(hit, t0s + tau / sig_t, ts)
        return ts
    tau = -torch.log1p(-torch.rand(n, device=G.dev, dtype=DT, generator=gen))
    L = torch.stack([s[0] for s in segs], 1)
    t0 = torch.stack([s[1] for s in segs], 1)
    order = torch.argsort(t0, 1)
    L, t0 = torch.gather(L, 1, order), torch.gather(t0, 1, order)
    for s in range(L.shape[1]):
        hit = torch.isinf(ts) & (L[:, s] > 0) & (tau < sig_t * L[:, s])
        ts = torch.where(hit, t0[:, s] + tau / sig_t, ts)
        tau = tau - sig_t * L[:, s]
    return ts


def fog_trans(boxes, sig_t, o, d, tmax):
    tot = torch.zeros(len(o), device=G.dev, dtype=DT)
    for lo, hi in boxes:
        tot = (
            tot
            + box_segment(
                torch.tensor(lo, device=G.dev, dtype=DT),
                torch.tensor(hi, device=G.dev, dtype=DT),
                o,
                d,
                tmax,
            )[0]
        )
    return torch.exp(-sig_t * tot)


def nee(sc, occl, p, ns, is_fog, f, gen):
    """Light from the lamp at p by one lamp sample: f = BSDF value (albedo / pi) or fog albedo / (4 pi);
    ns: oriented surface normal (unused for fog). Returns (n, 3)."""
    lamp = sc["lamp"]
    u = _kr.urand(gen, len(p), _kr.NEE, 2)
    q = lamp.c + u[:, :1] * lamp.e1 + u[:, 1:] * lamp.e2
    L = q - p
    dist = L.norm(dim=1)
    wl = L / dist[:, None]
    cq = (-wl @ lamp.n).clamp(min=0)
    cp = torch.where(is_fog, torch.ones_like(dist), dot(ns, wl).clamp(min=0))
    ok = (cq > 0) & (cp > 0)
    t, _, _ = nearest(occl, p, wl)
    ok &= t > dist * (1 - 1e-9)
    tr = (
        fog_trans(sc["fog"], sc["sigma_s"] + sc["sigma_a"], p, wl, dist)
        if sc["fog"]
        else 1.0
    )
    g = cp * cq / (dist * dist) * lamp.area
    return f * (lamp.mat.Le[None] * (g * tr * ok)[:, None])


def render(
    sc,
    cam,
    spp,
    seed=0,
    nee_on=True,
    batch_paths=1 << 19,
    max_events=400,
    matched=False,
    ns_cap=40,
):
    """matched=True: keyed random numbers (bolt.keyed_random), no Russian roulette, paths cut after ns_cap smoothing events."""
    prims = sc["prims"]
    occl = [p for p in prims if p is not sc["lamp"]]
    kind, alb, ior, Le = material_table(prims)
    sig_t = sc["sigma_s"] + sc["sigma_a"]
    alb_fog = sc["sigma_s"] / sig_t
    npx = cam["w"] * cam["h"]
    gen = torch.Generator(device=G.dev)
    gen.manual_seed(seed)
    S = torch.zeros((npx, 4, 3), device=G.dev, dtype=DT)
    Q = torch.zeros((npx, 4, 3), device=G.dev, dtype=DT)
    Qt = torch.zeros((npx, 3), device=G.dev, dtype=DT)
    chain = torch.zeros((npx, 3), device=G.dev, dtype=DT)
    k = max(1, batch_paths // npx)
    done = 0
    while done < spp:
        kk = min(k, spp - done)
        pix = torch.arange(npx, device=G.dev).repeat(kk)
        n = len(pix)
        pid = seed * (1 << 40) + done * npx + torch.arange(n, device=G.dev)
        z = torch.zeros(n, device=G.dev, dtype=torch.long)
        if matched:
            gen = _kr.KeyRNG(pid, z, z)
        o, d = camera(cam, pix, gen)
        thr = torch.ones((n, 3), device=G.dev, dtype=DT)
        ns_ = torch.zeros(n, device=G.dev, dtype=torch.long)
        sh = torch.zeros(n, device=G.dev, dtype=torch.long)
        idx = torch.arange(n, device=G.dev)
        acc = torch.zeros((n, 4, 3), device=G.dev, dtype=DT)
        ach = torch.zeros((n, 3), device=G.dev, dtype=DT)
        for ev in range(max_events):
            if len(idx) == 0:
                break
            if matched:
                gen = _kr.KeyRNG(pid[idx], ns_, sh)
            t, pi, ng = nearest(prims, o, d)
            ts = (
                fog_flight(sc["fog"], sig_t, o, d, t, gen)
                if sc["fog"]
                else torch.full_like(t, INF)
            )
            scat = ts < t
            surf = (~scat) & torch.isfinite(t)
            tt = torch.where(scat, ts, torch.where(surf, t, torch.zeros_like(t)))
            p = o + tt[:, None] * d
            mk = torch.where(surf, kind[pi.clamp(min=0)], torch.full_like(pi, -1))
            cls = ns_.clamp(max=3)
            new_d = d.clone()
            keep = torch.zeros(len(idx), dtype=torch.bool, device=G.dev)
            # emitters
            em = surf & (mk == 3)
            front = em & (dot(d, ng) < 0)
            if nee_on:
                count = front & ((ns_ == 0) | (sh >= 1))
            else:
                count = front
            if count.any():
                r = torch.nonzero(count)[:, 0]
                val = thr[r] * Le[pi[r]]
                acc[idx[r], cls[r]] += val
                ch = (ns_[r] >= 1) & (sh[r] >= 1)
                ach[idx[r[ch]]] += val[ch]
            # diffuse and fog: smoothing vertices
            dif = surf & (mk == 0)
            smooth = dif | scat
            if smooth.any():
                r = torch.nonzero(smooth)[:, 0]
                isf = scat[r]
                ngr = ng[r]
                nsr = torch.where((dot(d[r], ngr) < 0)[:, None], ngr, -ngr)
                fr = torch.where(
                    isf[:, None],
                    torch.full_like(thr[r], alb_fog / (4 * math.pi)),
                    alb[pi[r].clamp(min=0)] / math.pi,
                )
                gr = gen.sub(r) if matched else gen
                if nee_on:
                    c = thr[r] * nee(sc, occl, p[r], nsr, isf, fr, gr)
                    acc[idx[r], (ns_[r] + 1).clamp(max=3)] += c
                U = _kr.urand(gr, len(r), _kr.DIR, 2) if matched else None
                nd = torch.where(
                    isf[:, None],
                    uniform_sphere(len(r), gen, u=U),
                    cos_hemisphere(nsr, gen, u=U),
                )
                new_d[r] = nd
                thr[r] = thr[r] * torch.where(
                    isf[:, None],
                    torch.full_like(thr[r], alb_fog),
                    alb[pi[r].clamp(min=0)],
                )
                ns_[r] += 1
                sh[r] = 0
                keep[r] = True
            mir = surf & (mk == 1)
            if mir.any():
                r = torch.nonzero(mir)[:, 0]
                new_d[r] = reflect(d[r], ng[r])
                thr[r] = thr[r] * alb[pi[r]]
                sh[r] += 1
                keep[r] = True
            die = surf & (mk == 2)
            if die.any():
                r = torch.nonzero(die)[:, 0]
                rd, F, td, _ = _dielectric(d[r], ng[r], ior[pi[r]])
                if matched:
                    u = _kr.urand(gen.sub(r), len(r), _kr.DIEL, 1)[:, 0]
                else:
                    u = torch.rand(len(r), device=G.dev, dtype=DT, generator=gen)
                new_d[r] = torch.where((u < F)[:, None], rd, td)
                thr[r] = thr[r] * alb[pi[r]]
                sh[r] += 1
                keep[r] = True
            if matched:
                keep &= ns_ <= ns_cap
            elif ev >= 4:
                qv = thr.max(1).values.clamp(max=1.0)
                surv = torch.rand(len(qv), device=G.dev, dtype=DT, generator=gen) < qv
                thr = thr / qv.clamp(min=1e-12)[:, None]
                keep &= surv
            idx, o, d, thr, ns_, sh = (
                idx[keep],
                p[keep],
                new_d[keep],
                thr[keep],
                ns_[keep],
                sh[keep],
            )
            o = o + EPS * d
        S.index_add_(0, pix, acc)
        Q.index_add_(0, pix, acc * acc)
        tot = acc.sum(1)
        Qt.index_add_(0, pix, tot * tot)
        chain.index_add_(0, pix, ach)
        done += kk
    return stats(S, Q, Qt, spp, extra=dict(chain=chain / spp))


def _dielectric(d, ng, ior):
    """dielectric_branches with a per-ray index."""
    c = dot(d, ng)
    out = c < 0
    ns = torch.where(out[:, None], ng, -ng)
    ci = (-dot(d, ns)).clamp(0, 1)
    n1 = torch.where(out, torch.ones_like(c), ior)
    n2 = torch.where(out, ior, torch.ones_like(c))
    F = fresnel(ci, n1, n2)
    eta = n1 / n2
    kk = torch.clamp(1 - eta * eta * (1 - ci * ci), min=0)
    td = eta[:, None] * d + (eta * ci - torch.sqrt(kk))[:, None] * ns
    return reflect(d, ns), F, normalize(td), 1 - F


def stats(S, Q, Qt, spp, extra=None):
    """Per-pixel means and standard errors (per class and total)."""
    m = S / spp
    var = (Q / spp - m * m).clamp(min=0) * spp / max(spp - 1, 1)
    mt = m.sum(1)
    vt = (Qt / spp - mt * mt).clamp(min=0) * spp / max(spp - 1, 1)
    out = dict(
        cls=m, cls_se=torch.sqrt(var / spp), img=mt, se=torch.sqrt(vt / spp), spp=spp
    )
    if extra:
        out.update(extra)
    return out


def compare(a, se_a, b, se_b, mask=None):
    """Two independent estimates of one picture: image-level relative difference with its standard error, the
    per-pixel z-scores' mean / std / share above 3, the L1 difference against the L1 that noise alone gives.
    """
    a, b = a.reshape(-1), b.reshape(-1)
    s = torch.sqrt(se_a.reshape(-1) ** 2 + se_b.reshape(-1) ** 2)
    if mask is not None:
        mk = mask.reshape(-1)
        a, b, s = a[mk], b[mk], s[mk]
    tot = b.sum()
    rel = float((a - b).sum() / tot)
    rel_se = float(torch.sqrt((s * s).sum()) / tot)
    ok = s > 0
    z = (a - b)[ok] / s[ok]
    l1 = float((a - b).abs().sum() / tot)
    l1_noise = float(s.sum() * math.sqrt(2 / math.pi) / tot)
    return dict(rel=rel, rel_se=rel_se, z_mean=float(z.mean()), z_std=float(z.std()),
                z_gt3=float((z.abs() > 3).double().mean()), l1=l1, l1_noise=l1_noise)  # fmt: skip
