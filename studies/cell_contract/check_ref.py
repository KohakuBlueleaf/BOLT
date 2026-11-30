"""Check 0: the reference tracer (bolt.path_tracer, K0's global tracer) with next-event estimation (NEE) against the
same tracer without it, on the full room: two unbiased estimators of one picture. Also prints the share of each path
class in the picture.

Run:  python check_ref.py [spp]      (spp of the NEE run, default 2048: about 1 minute on a GPU)
"""

import json
import sys
import time

import numpy as np

from bolt import path_tracer, toy_room
from study import REC

# samples a pixel of the run with NEE; the run without NEE takes twice as many
SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
cam = toy_room.CAMERA
out = {}

sc = toy_room.scene("full")
t0 = time.perf_counter()
a = path_tracer.render(sc, cam, SPP, seed=2, nee_on=True)
t1 = time.perf_counter()
b = path_tracer.render(sc, cam, SPP * 2, seed=3, nee_on=False)
print(f"REF full: NEE {t1-t0:.1f} s, no NEE {time.perf_counter()-t1:.1f} s", flush=True)
c = path_tracer.compare(a["img"], a["se"], b["img"], b["se"])
print("REF NEE vs no NEE (full room):", c)
out["nee_vs_nonee"] = c
cl = a["cls"].sum((0, 2)) / a["img"].sum()
print("class shares (NEE):", [round(float(x), 4) for x in cl])
out["class_shares"] = [float(x) for x in cl]
np.save(
    REC / "ref_full_preview.npy", a["img"].reshape(cam["h"], cam["w"], 3).cpu().numpy()
)
json.dump(out, open(REC / "check_ref.json", "w"), indent=1)
