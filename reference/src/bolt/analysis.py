"""Comparison of a rendered picture with a reference: pooling of independent runs, the per-class difference, the
error map and its spatial character (the bias part and its correlation length)."""

import math

import torch

from bolt.guard import G


def per_class(a, R):
    """Relative difference per class (whole picture, all channels) with its standard error, from the per-pixel
    standard errors of the class's channel sum (cls_se_sum), pixels independent."""
    res = []
    for k in range(4):
        x, y = a["cls"][:, k].sum(), R["cls"][:, k].sum()
        se = torch.sqrt(
            (a["cls_se_sum"][:, k] ** 2).sum() + (R["cls_se_sum"][:, k] ** 2).sum()
        )
        res.append(
            dict(
                rel=float(x / y - 1),
                rel_se=float(se / y),
                share=float(y / R["img"].sum()),
            )
        )
    return res


def error_character(a, R, w, h, rmax=8, part="img"):
    """Error map of the picture (green channel, relative to the mean pixel), its rms against the rms that noise alone
    gives, and the autocorrelation of the excess (bias) part: C_b(r) = cov(r) / (var - var_noise), radially averaged
    over integer offsets; the correlation length = where C_b first falls below 1/e (linear interpolation).
    """
    if part == "img":
        e = (
            a["img"][:, 1] - R["img"][:, 1]
        )  # one channel (green): its noise variance is known exactly
        vn = a["se"][:, 1] ** 2 + R["se"][:, 1] ** 2
    else:  # classes >= 2 only (where the field's error lives); a run without c23_se: the bound (se2 + se3)^2
        e = (a["cls"][:, 2, 1] + a["cls"][:, 3, 1]) - (
            R["cls"][:, 2, 1] + R["cls"][:, 3, 1]
        )
        sa = (
            a["c23_se"][:, 1]
            if "c23_se" in a
            else a["cls_se"][:, 2, 1] + a["cls_se"][:, 3, 1]
        )
        vn = sa**2 + (R["cls_se"][:, 2, 1] + R["cls_se"][:, 3, 1]) ** 2
    m = R["img"][:, 1].mean()
    e, vn = e / m, vn / (m * m)
    E = e.reshape(h, w)
    E0 = E - E.mean()
    var = float((E0 * E0).mean())
    var_n = float(vn.mean())
    var_b = var - var_n
    C = {}
    for dy in range(-rmax, rmax + 1):
        for dx in range(-rmax, rmax + 1):
            r = math.hypot(dx, dy)
            if r == 0 or r > rmax:
                continue
            a1 = E0[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)]
            a2 = E0[max(0, -dy) : h + min(0, -dy), max(0, -dx) : w + min(0, -dx)]
            C.setdefault(round(r), []).append(float((a1 * a2).mean()))
    rs = sorted(C)
    cb = [sum(C[r]) / len(C[r]) / var_b if var_b > 0 else float("nan") for r in rs]
    ell = float("nan")
    prev_r, prev_c = 0, 1.0
    for r, c in zip(rs, cb):
        if c < math.exp(-1):
            ell = prev_r + (prev_c - math.exp(-1)) / (prev_c - c) * (r - prev_r)
            break
        prev_r, prev_c = r, c
    return dict(rms=math.sqrt(var), rms_noise=math.sqrt(var_n), rms_excess=math.sqrt(max(var_b, 0)),
                mean=float(E.mean()), C_excess={int(r): round(c, 3) for r, c in zip(rs, cb)}, corr_len_px=ell,
                l1=float(e.abs().sum() / R["img"][:, 1].sum()), map=E.cpu())  # fmt: skip


def _pool(runs):
    """Independent runs (result, samples a pixel) pooled with weights by their samples: the means, and every standard
    error in quadrature (per entry, and of the channel sums when every run has them)."""
    runs = [
        ({k: (v.to(G.dev) if torch.is_tensor(v) else v) for k, v in r.items()}, n)
        for r, n in runs
    ]
    N = sum(n for _, n in runs)
    out = {k: sum(r[k] * n for r, n in runs) / N for k in ("img", "cls")}
    out["se"] = torch.sqrt(sum((r["se"] * n) ** 2 for r, n in runs)) / N
    out["cls_se"] = torch.sqrt(sum((r["cls_se"] * n) ** 2 for r, n in runs)) / N
    for k in ("c23_se", "se_sum", "cls_se_sum"):
        if all(k in r for r, _ in runs):
            out[k] = torch.sqrt(sum((r[k] * n) ** 2 for r, n in runs)) / N
    out["spp"] = N
    return out


def pool(runs):
    return _pool(runs)


def _map(x, R, part):
    if part == "img":
        e = x["img"][:, 1] - R["img"][:, 1]
    else:
        e = (x["cls"][:, 2, 1] + x["cls"][:, 3, 1]) - (
            R["cls"][:, 2, 1] + R["cls"][:, 3, 1]
        )
    return e / R["img"][:, 1].mean()


def cross_character(xa, xb, RA, RB, w, h, part="c23", rmax=8):
    """The bias part of an error map without a noise model: two independent renders against two independent
    references, e_a = x_a - R_A, e_b = x_b - R_B; their noises are independent, so E[e_a(p) e_b(p + delta)] is the
    bias autocovariance. Returns its value at 0 (the bias variance, with its standard error), the normalised
    autocorrelation C(r) (radial, integer r) and the correlation length (first fall below 1/e).
    """
    ea, eb = _map(xa, RA, part).reshape(h, w), _map(xb, RB, part).reshape(h, w)
    ea, eb = ea - ea.mean(), eb - eb.mean()
    prod = ea * eb
    c0 = float(prod.mean())
    c0_se = float(prod.std() / math.sqrt(prod.numel()))
    C = {}
    for dy in range(-rmax, rmax + 1):
        for dx in range(-rmax, rmax + 1):
            r = math.hypot(dx, dy)
            if r == 0 or r > rmax:
                continue
            a1 = ea[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)]
            a2 = eb[max(0, -dy) : h + min(0, -dy), max(0, -dx) : w + min(0, -dx)]
            C.setdefault(round(r), []).append(float((a1 * a2).mean()))
    rs = sorted(C)
    cr = [sum(C[r]) / len(C[r]) / c0 for r in rs]
    ell = float("nan")
    prev_r, prev_c = 0, 1.0
    for r, c in zip(rs, cr):
        if c < math.exp(-1):
            ell = prev_r + (prev_c - math.exp(-1)) / (prev_c - c) * (r - prev_r)
            break
        prev_r, prev_c = r, c
    return dict(bias_var=c0, bias_var_se=c0_se, bias_rms=math.sqrt(max(c0, 0)), bias_rms_2se=math.sqrt(max(c0 + 2 * c0_se, 0)),
                C={int(r): round(c, 3) for r, c in zip(rs, cr)}, corr_len_px=ell,
                noise_rms_a=float(ea.std()), noise_rms_b=float(eb.std()), map=(0.5 * (ea + eb)).cpu())  # fmt: skip
