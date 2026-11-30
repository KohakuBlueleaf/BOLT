"""Check (i), pooled: all K4 traced runs (seeds 303, 909, 1313; 3 x 2048 spp) against all reference runs (REF_a 8192,
REF_b 2048, six null runs 2048: 22,528 spp), per class.  Run after check_i_traced.py, check_i_k4repeat.py,
check_i_null.py:  python check_i_pool.py"""

import json
import torch
from bolt import path_tracer
from study import REC

P = torch.load(REC / "check_i_pics.pt")
k4 = [(P["K4"], 2048)] + [
    (torch.load(REC / f"check_i_k4_seed{s}.pt"), 2048) for s in (909, 1313)
]
rf = [(P["REF_a"], 8192), (P["REF_b"], 2048)] + [
    (torch.load(REC / f"check_i_null_{i}.pt"), 2048) for i in range(6)
]


def pool(runs, key, sek):
    N = sum(n for _, n in runs)
    m = sum(r[key] * n for r, n in runs) / N
    se = torch.sqrt(sum((r[sek] * n) ** 2 for r, n in runs)) / N
    return m, se, N


out = {}
for k in range(4):
    a, sa, na = pool(k4, "cls", "cls_se")
    b, sb, nb = pool(rf, "cls", "cls_se")
    c = path_tracer.compare(a[:, k], sa[:, k], b[:, k], sb[:, k])
    out[f"class{k}"] = c
    print(
        f"class {k}: K4 ({na} spp) vs REF ({nb} spp): rel {c['rel']*100:+.3f}% +- {c['rel_se']*100:.3f}%"
    )
a, sa, _ = pool(k4, "img", "se")
b, sb, _ = pool(rf, "img", "se")
c = path_tracer.compare(a, sa, b, sb)
out["total"] = c
print(f"total: rel {c['rel']*100:+.3f}% +- {c['rel_se']*100:.3f}%")
json.dump(out, open(REC / "check_i_pool.json", "w"), indent=1)
