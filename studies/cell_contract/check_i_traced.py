"""Check (i): the fully traced limit. Every cell answers rays from its own content; the global algorithm only carries
rays between cell boundaries (and, for K4, holds the label and does next-event estimation through connect /
transmit / receive). Each picture is compared with the global reference path tracer (bolt.path_tracer, K0's tracer), and
two reference runs with different seeds give the null statistics of the comparison.

Pictures: 32 x 24, camera inside the fog cell. Content accesses made outside a cell's own code are counted
(G.outside) and must be 0 for K1 and K4.

Run:  python check_i_traced.py [spp]      (~6 minutes in all at 2048 spp; each run < 2 minutes)
"""

import json
import sys
import time

import torch

from bolt import path_tracer, toy_room, world
from bolt.guard import G
from study import REC

SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
cam = toy_room.CAMERA
sc = toy_room.scene("full")
w = world.make_world(sc)
out = dict(spp=SPP, runs={})
pics = {}


def run(name, fn):
    G.reset()
    t0 = time.perf_counter()
    r = fn()
    snap = G.snapshot()
    snap["seconds"] = round(time.perf_counter() - t0, 1)
    out["runs"][name] = dict(counters=snap)
    pics[name] = r
    print(name, snap, flush=True)
    return r


refA = run("REF_a", lambda: path_tracer.render(sc, cam, 4 * SPP, seed=101))
refB = run("REF_b", lambda: path_tracer.render(sc, cam, SPP, seed=202))
k4 = run("K4", lambda: world.render_k4(w, cam, SPP, seed=303))
k1 = run("K1", lambda: world.render_k1(w, cam, SPP, seed=404))
k3 = run("K3", lambda: world.render_k3(w, cam, SPP, seed=505))

for name in ("REF_b", "K4", "K1", "K3"):
    r = pics[name]
    c = path_tracer.compare(r["img"], r["se"], refA["img"], refA["se"])
    out["runs"][name]["vs_REF_a"] = c
    line = (
        f"{name:6s} total: rel {c['rel']*100:+.2f}% +- {c['rel_se']*100:.2f}%  z mean {c['z_mean']:+.3f} std {c['z_std']:.3f}"
        f"  |z|>3 {c['z_gt3']*100:.2f}%  L1 {c['l1']*100:.2f}% (noise alone {c['l1_noise']*100:.2f}%)"
    )
    print(line)
    if name != "K1":
        per = []
        for k in range(4):
            pc = path_tracer.compare(
                r["cls"][:, k],
                r["cls_se"][:, k],
                refA["cls"][:, k],
                refA["cls_se"][:, k],
            )
            per.append(pc)
            print(
                f"        class {k}: rel {pc['rel']*100:+.2f}% +- {pc['rel_se']*100:.2f}%  z mean {pc['z_mean']:+.3f} std {pc['z_std']:.3f}"
            )
        out["runs"][name]["per_class_vs_REF_a"] = per
shares = (refA["cls"].sum((0, 2)) / refA["img"].sum()).tolist()
out["ref_class_shares"] = shares
print("REF class shares", [round(x, 4) for x in shares])
json.dump(out, open(REC / "check_i.json", "w"), indent=1)
torch.save(
    {k: {kk: v for kk, v in p.items() if torch.is_tensor(v)} for k, p in pics.items()},
    REC / "check_i_pics.pt",
)
