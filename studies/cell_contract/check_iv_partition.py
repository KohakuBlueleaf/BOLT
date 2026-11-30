"""Check (iv-a): K4's partition of paths in the renderer, and two cases built to break it.

K4 (traced): every path is carried by the ray form until its first smoothing event and by the smoothing events'
continuations after it; the label (smoothing events so far, sharp vertices since the last one) travels WITH THE PATH
across cell boundaries. Its per-class pictures are compared with the reference's per-class pictures (check (i) and its
repeats hold those numbers; this script adds the two breaks):

  break 1, label='reset': the label is reset whenever the path crosses a cell boundary (the partition decided per
           cell, by 'no smoothing event inside THIS cell'). An emitter reached in a straight line after a smoothing
           event in another cell is then counted by the ray form although the smoothing event's next-event estimate
           already took it. Predicted excess = the next-event contributions whose connection crossed at least one
           boundary (tallied by the correct run).
  break 2, chain=False: an emitter reached through sharp vertices after a smoothing event is never counted (every
           class handed to next-event estimation alone; caustics through glass / water / the mirror have no owner).
           Predicted deficit = the reference's tally of exactly those emitter hits (REF_a 'chain').

Run:  python check_iv_partition.py [spp]      (~3 minutes at 1024 spp; each run < 1.5 minutes)
"""

import json
import sys

import torch

from bolt import path_tracer, toy_room, world
from bolt.guard import G
from study import REC

SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
cam = toy_room.CAMERA
sc = toy_room.scene("full")
w = world.make_world(sc)
refA = torch.load(REC / "check_i_pics.pt")["REF_a"]
out = dict(spp=SPP)
runs = {}
for name, kw, seed in (
    ("correct", {}, 31),
    ("reset", dict(label="reset"), 32),
    ("nochain", dict(chain=False), 33),
):
    G.reset()
    runs[name] = world.render_k4(w, cam, SPP, seed=seed, **kw)
    print(name, "outside accesses", G.outside, flush=True)


def tot(x):
    return float(x.sum())


c, r1, r2 = runs["correct"], runs["reset"], runs["nochain"]
I = tot(refA["img"])
se = lambda r: float(torch.sqrt((r["se"] ** 2).sum()))  # noqa: E731
res = {}
# break 1: reset - correct vs the crossing next-event tally of the correct run
d1, p1 = tot(r1["img"]) - tot(c["img"]), tot(c["cross"])
res["break1_reset"] = dict(excess=d1 / I, excess_se=(se(r1) ** 2 + se(c) ** 2) ** 0.5 / I, predicted=p1 / I,
                           vs_ref=path_tracer.compare(r1["img"], r1["se"], refA["img"], refA["se"]))  # fmt: skip
# break 2: correct - nochain vs REF's chain tally
d2, p2 = tot(c["img"]) - tot(r2["img"]), tot(refA["chain"])
res["break2_nochain"] = dict(deficit=d2 / I, deficit_se=(se(r2) ** 2 + se(c) ** 2) ** 0.5 / I, predicted=p2 / I,
                             vs_ref=path_tracer.compare(r2["img"], r2["se"], refA["img"], refA["se"]))  # fmt: skip
res["correct_vs_ref"] = path_tracer.compare(c["img"], c["se"], refA["img"], refA["se"])
res["correct_per_class"] = [
    path_tracer.compare(
        c["cls"][:, k], c["cls_se"][:, k], refA["cls"][:, k], refA["cls_se"][:, k]
    )
    for k in range(4)
]
res["reset_per_class_excess"] = [
    float((r1["cls"][:, k].sum() - c["cls"][:, k].sum()) / I) for k in range(4)
]
res["nochain_per_class_deficit"] = [
    float((c["cls"][:, k].sum() - r2["cls"][:, k].sum()) / I) for k in range(4)
]
out.update(res)
b1, b2 = res["break1_reset"], res["break2_nochain"]
print(
    f"correct: total {res['correct_vs_ref']['rel']*100:+.2f}% +- {res['correct_vs_ref']['rel_se']*100:.2f}% against REF"
)
print(
    f"break 1 (label reset at boundaries): picture {b1['excess']*100:+.2f}% +- {b1['excess_se']*100:.2f}% of the "
    f"picture; predicted {b1['predicted']*100:+.2f}%; against REF {b1['vs_ref']['rel']*100:+.2f}%"
)
print(
    "   excess by class (% of picture):",
    [round(x * 100, 2) for x in res["reset_per_class_excess"]],
)
print(
    f"break 2 (no sharp chain after smoothing): picture -{b2['deficit']*100:.2f}% +- {b2['deficit_se']*100:.2f}%; "
    f"predicted -{b2['predicted']*100:.2f}%; against REF {b2['vs_ref']['rel']*100:+.2f}%"
)
print(
    "   deficit by class (% of picture):",
    [round(x * 100, 2) for x in res["nochain_per_class_deficit"]],
)
json.dump(out, open(REC / "check_iv_partition.json", "w"), indent=1)
torch.save(
    {k: {kk: v for kk, v in r.items() if torch.is_tensor(v)} for k, r in runs.items()},
    REC / "check_iv_pics.pt",
)
