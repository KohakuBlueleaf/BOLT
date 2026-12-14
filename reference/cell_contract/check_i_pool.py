"""Check (i), pooled: all K4 traced runs (seeds 303, 909, 1313; 3 x 2048 spp) against all reference runs (REF_a 8192,
REF_b 2048, six null runs 2048: 22,528 spp), per class.  Run after check_i_traced.py, check_i_k4repeat.py,
check_i_null.py:  python check_i_pool.py"""

import json
import torch
from bolt import analysis, path_tracer
from study import REC

P = torch.load(REC / "check_i_pics.pt")
k4 = [(P["K4"], 2048)] + [
    (torch.load(REC / f"check_i_k4_seed{s}.pt"), 2048) for s in (909, 1313)
]
rf = [(P["REF_a"], 8192), (P["REF_b"], 2048)] + [
    (torch.load(REC / f"check_i_null_{i}.pt"), 2048) for i in range(6)
]


out = {}
a, b = analysis.pool(k4), analysis.pool(rf)
for k in range(4):
    c = path_tracer.compare(a, b, k)
    out[f"class{k}"] = c
    print(
        f"class {k}: K4 ({a['spp']} spp) vs REF ({b['spp']} spp): rel {c['rel']*100:+.3f}% +- {c['rel_se']*100:.3f}%"
    )
c = path_tracer.compare(a, b)
out["total"] = c
print(f"total: rel {c['rel']*100:+.3f}% +- {c['rel_se']*100:.3f}%")
json.dump(out, open(REC / "check_i_pool.json", "w"), indent=1)
