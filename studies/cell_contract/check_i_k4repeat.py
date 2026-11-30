"""Check (i), repeat: K4 traced with two more seeds (2048 spp each), compared per class with REF_a of check_i_traced.py,
to decide whether the small class-1 / class-2 offsets of the first runs are noise.  Run: python check_i_k4repeat.py
"""

import json
import torch
from bolt import path_tracer, toy_room, world
from bolt.guard import G
from study import REC

cam = toy_room.CAMERA
sc = toy_room.scene("full")
w = world.make_world(sc)
refA = torch.load(REC / "check_i_pics.pt")["REF_a"]
out = {}
for seed in (909, 1313):
    G.reset()
    r = world.render_k4(w, cam, 2048, seed=seed)
    per = [
        path_tracer.compare(
            r["cls"][:, k], r["cls_se"][:, k], refA["cls"][:, k], refA["cls_se"][:, k]
        )
        for k in range(4)
    ]
    tot = path_tracer.compare(r["img"], r["se"], refA["img"], refA["se"])
    out[seed] = dict(total=tot, per_class=per, outside=G.outside)
    print(
        seed,
        f"total {tot['rel']*100:+.2f} +- {tot['rel_se']*100:.2f}",
        " ".join(
            f"c{k} {c['rel']*100:+.2f}+-{c['rel_se']*100:.2f}"
            for k, c in enumerate(per)
        ),
        "outside",
        G.outside,
        flush=True,
    )
    torch.save(
        {k: v for k, v in r.items() if torch.is_tensor(v)},
        REC / f"check_i_k4_seed{seed}.pt",
    )
json.dump(out, open(REC / "check_i_k4repeat.json", "w"), indent=1)
