"""The check of the standard error itself: the reference tracer renders the full room with N independent seeds, and
the empirical standard deviation of the picture total over the seeds is set against the standard error the renderer
quotes for one run (from the per-pixel errors of the channel sums, pixels independent). The same is done for each
class's total. Also printed: the error a flattening of (pixel, channel) entries would quote, which treats the three
channels of a pixel as independent although they come from the same paths.

It passes when the ratio (empirical / quoted) of the picture total, with and without NEE, lies in the two-sided 95 % range of the ratio of a sample standard
deviation of N normal values to the true one: sqrt(chi2_{0.025, N-1} / (N - 1)) to sqrt(chi2_{0.975, N-1} / (N - 1))
(the chi-square quantiles by the Wilson-Hilferty approximation). The classes' ratios are printed, not judged:
with ten ratios, one outside a 95 % range is expected by chance.

Run:  python check_error.py [spp [N]]      (default 256 spp, 24 seeds, with and without NEE: about 4 minutes on a GPU)
"""

import json
import math
import sys

import torch

from bolt import path_tracer, toy_room
from study import REC

SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 256
N = int(sys.argv[2]) if len(sys.argv) > 2 else 24
SEEDS = range(400, 400 + N)


def chi2_quantile(p, k):
    """Wilson-Hilferty: chi2_p(k) ~ k (1 - 2 / (9k) + z_p sqrt(2 / (9k)))^3."""
    z = math.sqrt(2) * torch.special.erfinv(torch.tensor(2 * p - 1.0)).item()
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


lo = math.sqrt(chi2_quantile(0.025, N - 1) / (N - 1))
hi = math.sqrt(chi2_quantile(0.975, N - 1) / (N - 1))
sc = toy_room.scene("full")
cam = toy_room.CAMERA
out = dict(spp=SPP, seeds=list(SEEDS), pass_range=[lo, hi], runs={})
ok = True
for nee_on in (True, False):
    tot, quoted, flat = [], [], []
    for s in SEEDS:
        r = path_tracer.render(sc, cam, SPP, seed=s, nee_on=nee_on)
        tot.append(torch.cat([r["img"].sum()[None], r["cls"].sum((0, 2))]))
        quoted.append(
            torch.cat(
                [
                    torch.sqrt((r["se_sum"] ** 2).sum())[None],
                    torch.sqrt((r["cls_se_sum"] ** 2).sum(0)),
                ]
            )
        )
        flat.append(
            torch.cat(
                [
                    torch.sqrt((r["se"] ** 2).sum())[None],
                    torch.sqrt((r["cls_se"] ** 2).sum((0, 2))),
                ]
            )
        )
    tot, quoted, flat = (torch.stack(x) for x in (tot, quoted, flat))
    emp = tot.std(0)
    q, f = quoted.mean(0), flat.mean(0)
    rows = {}
    for j, name in enumerate(["total", "class0", "class1", "class2", "class3"]):
        ratio = float(emp[j] / q[j])
        rows[name] = dict(empirical_sd=float(emp[j]), quoted_se=float(q[j]), ratio=ratio,
                          flattened_se=float(f[j]), ratio_to_flattened=float(emp[j] / f[j]),
                          passes=lo <= ratio <= hi)  # fmt: skip
        if name == "total":
            ok &= lo <= ratio <= hi
        print(f"{'NEE' if nee_on else 'no NEE':6s} {name:6s}: empirical sd {emp[j]:.4g}, quoted {q[j]:.4g} "
              f"(ratio {ratio:.2f}); flattened entries {f[j]:.4g} (ratio {emp[j] / f[j]:.2f})", flush=True)  # fmt: skip
    out["runs"]["nee" if nee_on else "no_nee"] = rows
out["passes"] = bool(ok)
print(
    f"pass range of the ratio for {N} seeds: {lo:.3f} .. {hi:.3f}; {'PASS' if ok else 'FAIL'}"
)
json.dump(out, open(REC / "check_error.json", "w"), indent=1)
