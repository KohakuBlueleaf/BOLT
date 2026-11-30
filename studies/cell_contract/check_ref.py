"""Check 0: the reference tracer (bolt.path_tracer, K0's global tracer) with next-event estimation (NEE) against the
same tracer without it (BSDF sampling only), on the full room: two unbiased estimators of one picture.

K independent pairs: pair i renders with NEE at SPP samples a pixel (seed 100 + i) and without NEE at 2 SPP (seed
1100 + i), so no pair shares a seed with another or between its two estimators. Each pair's relative difference of
the picture total and of each class's total (relative to that class) is recorded; the result is the mean over the
pairs with its empirical standard error (the spread of the pairs / sqrt(K)), beside the mean of the errors each pair
quotes.

Run:  python check_ref.py run [first last [spp]]   pairs first..last (default 0 5, spp 4096): about 2 minutes a pair
                                                   on a GPU; each pair writes records/check_ref_pair<i>.pt
      python check_ref.py pool                     the mean over every pair recorded"""

import json
import math
import sys
import time

import torch

from bolt import path_tracer, toy_room
from study import REC

PARTS = ["img", 0, 1, 2, 3]
NAMES = ["total", "class0", "class1", "class2", "class3"]

if sys.argv[1] == "run":
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    last = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    spp = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
    sc = toy_room.scene("full")
    cam = toy_room.CAMERA
    for i in range(first, last + 1):
        t0 = time.perf_counter()
        a = path_tracer.render(sc, cam, spp, seed=100 + i, nee_on=True)
        b = path_tracer.render(sc, cam, 2 * spp, seed=1100 + i, nee_on=False)
        c = {n: path_tracer.compare(a, b, p) for n, p in zip(NAMES, PARTS)}
        keep = ("img", "se", "se_sum", "cls", "cls_se", "cls_se_sum")
        torch.save(dict(spp=spp, seeds=(100 + i, 1100 + i), compare=c,
                        nee={k: a[k].cpu() for k in keep}, no_nee={k: b[k].cpu() for k in keep}),
                   REC / f"check_ref_pair{i}.pt")  # fmt: skip
        print(f"pair {i} ({spp} / {2 * spp} spp, {time.perf_counter() - t0:.0f} s): "
              + ", ".join(f"{n} {c[n]['rel'] * 100:+.3f} % +- {c[n]['rel_se'] * 100:.3f} %" for n in NAMES), flush=True)  # fmt: skip
else:
    pairs = sorted(REC.glob("check_ref_pair*.pt"), key=lambda p: int(p.stem[14:]))
    recs = [torch.load(p, weights_only=False) for p in pairs]
    K = len(recs)
    out = dict(
        pairs=K,
        spp=[r["spp"] for r in recs],
        seeds=[r["seeds"] for r in recs],
        parts={},
    )
    for n in NAMES:
        x = torch.tensor([r["compare"][n]["rel"] for r in recs], dtype=torch.float64)
        q = torch.tensor([r["compare"][n]["rel_se"] for r in recs], dtype=torch.float64)
        mean, sd = float(x.mean()), float(x.std())
        out["parts"][n] = dict(each=x.tolist(), mean=mean, empirical_sd=sd, mean_se=sd / math.sqrt(K),
                               quoted_se_mean=float(q.mean()))  # fmt: skip
        print(f"{n:6s}: mean of {K} pairs {mean * 100:+.3f} % +- {sd / math.sqrt(K) * 100:.3f} % (pairs' sd "
              f"{sd * 100:.3f} %, quoted per pair {float(q.mean()) * 100:.3f} %); each "
              + " ".join(f"{v * 100:+.3f}" for v in x.tolist()))  # fmt: skip
    json.dump(out, open(REC / "check_ref.json", "w"), indent=1)
