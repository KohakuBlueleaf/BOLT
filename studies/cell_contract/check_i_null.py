"""Check (i), null spread: six reference runs (2048 spp, independent seeds) compared with REF_a exactly as the
contract renderers are, per class. Gives the real spread of 'rel' (heavy-tailed per-pixel estimators make the quoted
standard error too small), against which the K4 / K1 / K3 offsets are judged.  Run: python check_i_null.py
"""

import json
import numpy as np
import torch
from bolt import path_tracer, toy_room
from study import REC

cam = toy_room.CAMERA
sc = toy_room.scene("full")
refA = torch.load(REC / "check_i_pics.pt")["REF_a"]
rows = []
for seed in range(6):
    r = path_tracer.render(sc, cam, 2048, seed=7000 + seed)
    per = [
        path_tracer.compare(
            r["cls"][:, k], r["cls_se"][:, k], refA["cls"][:, k], refA["cls_se"][:, k]
        )
        for k in range(4)
    ]
    tot = path_tracer.compare(r["img"], r["se"], refA["img"], refA["se"])
    rows.append(dict(total=tot, per_class=per))
    print(
        seed,
        f"total {tot['rel']*100:+.2f}+-{tot['rel_se']*100:.2f}",
        " ".join(
            f"c{k} {c['rel']*100:+.2f}+-{c['rel_se']*100:.2f}"
            for k, c in enumerate(per)
        ),
        flush=True,
    )
    torch.save(
        {k: v for k, v in r.items() if torch.is_tensor(v)},
        REC / f"check_i_null_{seed}.pt",
    )
emp = {"total": float(np.std([x["total"]["rel"] for x in rows], ddof=1))}
q = {"total": float(np.mean([x["total"]["rel_se"] for x in rows]))}
for k in range(4):
    emp[f"c{k}"] = float(np.std([x["per_class"][k]["rel"] for x in rows], ddof=1))
    q[f"c{k}"] = float(np.mean([x["per_class"][k]["rel_se"] for x in rows]))
print("empirical std of rel (%):", {k: round(v * 100, 3) for k, v in emp.items()})
print("mean quoted rel_se (%):  ", {k: round(v * 100, 3) for k, v in q.items()})
json.dump(
    dict(runs=rows, empirical_std=emp, quoted_se=q),
    open(REC / "check_i_null.json", "w"),
    indent=1,
)
