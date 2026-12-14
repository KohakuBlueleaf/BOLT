"""Matched random numbers: the reference and K4's traced renderer with MATCHED random numbers (bolt.keyed_random).

Every random number is keyed by what it decides (path id, smoothing events so far, sharp events since the last one,
purpose, the fog cell for a flight), so the two estimators draw the same number for the same decision and their paths
coincide until they differ. Russian roulette is off in both (it sits at different places in the two loops); paths end
after 24 smoothing events in both (energy beyond that is below 1e-4 of the picture, and the cut is the same in both).
The global reference flies through each fog box with its own keyed number (memoryless: the same law as one flight).
Four independent path sets (seeds) of 16 spp give the spread of the per-class differences.

Run:  python check_matched.py      (about 1.5 minutes)"""

import json
import statistics as st


from bolt import field, path_tracer, toy_room, world
from bolt.guard import G
from study import REC

cam = toy_room.CAMERA
sc = toy_room.scene("full")
w = world.make_world(sc)
SPP, SEEDS, CAP = 16, (1, 2, 3, 4), 24
rows = []
for s in SEEDS:
    a = path_tracer.render(sc, cam, SPP, seed=s, matched=True, ns_cap=CAP)
    G.reset()
    b = field.render_field(
        w, None, cam, SPP, traced=range(len(w.cells)), seed=s, matched=True, ns_cap=CAP
    )
    out = G.outside
    d = b["cls"] - a["cls"]
    rows.append(dict(seed=s, outside=out,
                     rel=[float(d[:, k].sum() / a["cls"][:, k].sum()) for k in range(4)],
                     rel_total=float(d.sum() / a["cls"].sum()),
                     pix_differing=[int((d[:, k].abs().sum(1) > 1e-12).sum()) for k in range(4)],
                     max_pix_rel=[float((d[:, k].abs().max() / a["cls"][:, k].mean()).item()) for k in range(4)],
                     share=[float(a["cls"][:, k].sum() / a["cls"].sum()) for k in range(4)]))  # fmt: skip
    print(rows[-1])
res = dict(spp_per_seed=SPP, seeds=list(SEEDS), ns_cap=CAP, runs=rows)
for k in range(4):
    v = [r["rel"][k] for r in rows]
    res[f"class{k}"] = dict(
        mean=st.mean(v), se=st.stdev(v) / len(v) ** 0.5, max_abs=max(abs(x) for x in v)
    )
v = [r["rel_total"] for r in rows]
res["total"] = dict(mean=st.mean(v), se=st.stdev(v) / len(v) ** 0.5)
json.dump(res, open(REC / "check_matched.json", "w"), indent=1)
for k in range(4):
    c = res[f"class{k}"]
    print(
        f"class {k}: K4 - REF = {c['mean']:+.2e} +- {c['se']:.1e} (relative; max over seeds {c['max_abs']:.1e})"
    )
print(f"total: {res['total']['mean']:+.2e} +- {res['total']['se']:.1e}")
