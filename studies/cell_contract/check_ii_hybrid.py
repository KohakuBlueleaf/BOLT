"""Check (ii): a hybrid world. Some cells are replaced by field-form-only cells (bolt.stored, K5: a table on their
face bins, no content at render time); the others keep answering rays (K4). Rendered with K4's renderer and compared
with the reference (records/check_i_pics.pt, REF_a; run check_i_traced.py first).

Stored sets:
  A  the four cells beside the camera, (0,0,2) (2,0,2) (0,1,2) (2,1,2): never hit first by a camera ray, looked
     through only at the picture's sides;
  B  the open-box cell (0,0,0): seen directly.
Each set at refinements (P, D) = (4, 16), (16, 64), (64, 256), (256, 1024) in mode 'project' (fresh rays through the
cell's own content binned in and out: the exact bin projection P_h M P_h in expectation), and at (16, 64) in mode
'table' (a stored table, N = 64 samples an out entry, the content no longer used).
Errors are reported over all pixels and split by pixels whose camera ray crosses a stored cell or not (the mask uses
the reference geometry, for the analysis only).

Run:  python check_ii_hybrid.py [spp]      (~10 minutes at 1024 spp; each run < 1 minute)
"""

import json
import sys
import time

import numpy as np
import torch

from bolt import path_tracer, toy_room, world
from bolt.geometry import nearest
from bolt.guard import G
from bolt.stored import StoredCell
from study import REC

SPP = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
cam = toy_room.CAMERA
sc = toy_room.scene("full")
refA = torch.load(REC / "check_i_pics.pt")["REF_a"]
SETS = dict(A=[(0, 0, 2), (2, 0, 2), (0, 1, 2), (2, 1, 2)], B=[(0, 0, 0)])
LEVELS = [(4, 16), (16, 64), (64, 256), (256, 1024)]


def crossing_mask(keys, w):
    gen = torch.Generator(device=G.dev)
    gen.manual_seed(9)
    npx = cam["w"] * cam["h"]
    pix = torch.arange(npx, device=G.dev).repeat(64)
    o, d = path_tracer.camera(cam, pix, gen)
    t, _, _ = nearest(sc["prims"], o, d)
    hit = torch.zeros(len(o), dtype=torch.bool, device=G.dev)
    ids = torch.tensor([w.idx[k] for k in keys], device=G.dev)
    for s in np.linspace(0.0005, 0.9995, 600):
        c = w.locate(o + (s * t)[:, None] * d)
        hit |= torch.isin(c, ids)
    frac = (
        torch.zeros(npx, device=G.dev, dtype=torch.float64).index_add_(
            0, pix, hit.double()
        )
        / 64
    )
    return frac > 0


out = dict(spp=SPP, runs={})
for sname, keys in SETS.items():
    for mode, levels in (("project", LEVELS), ("table", [(16, 64)])):
        for P, D in levels:
            w = world.make_world(sc)
            gen = torch.Generator(device=G.dev)
            gen.manual_seed(1000 + P)
            G.reset()
            t0 = time.perf_counter()
            entries = 0
            for k in keys:
                i = w.idx[k]
                sc_ = StoredCell(w.cells[i], P, D, 64, gen, mode=mode)
                entries += getattr(sc_, "entries", 0)
                w.cells[i] = sc_
            tb = time.perf_counter() - t0
            mask = crossing_mask(keys, w)
            G.reset()
            t0 = time.perf_counter()
            r = world.render_k4(w, cam, SPP, seed=77 + P)
            snap = G.snapshot()
            m3 = mask[:, None].expand(-1, 3)
            res = dict(all=path_tracer.compare(r["img"], r["se"], refA["img"], refA["se"]),
                       crossed=path_tracer.compare(r["img"], r["se"], refA["img"], refA["se"], mask=m3),
                       not_crossed=path_tracer.compare(r["img"], r["se"], refA["img"], refA["se"], mask=~m3),
                       pixels_crossed=int(mask.sum()), table_entries=entries, build_seconds=round(tb, 1),
                       render_seconds=round(time.perf_counter() - t0, 1), outside=snap["outside"],
                       table_reads=snap.get("table_reads", 0), stored_queries=snap.get("q_stored", 0))  # fmt: skip
            tag = f"{sname}_{mode}_P{P}_D{D}"
            out["runs"][tag] = res
            torch.save({"img": r["img"], "se": r["se"]}, REC / f"check_ii_{tag}.pt")
            f = (
                lambda c: f"rel {c['rel']*100:+.2f}% +- {c['rel_se']*100:.2f}%, L1 {c['l1']*100:.2f}% (noise {c['l1_noise']*100:.2f}%)"
            )  # noqa: E731
            print(
                f"{tag}: all {f(res['all'])} | crossed ({res['pixels_crossed']} px) {f(res['crossed'])} | not crossed "
                f"{f(res['not_crossed'])} | outside {res['outside']} | {res['render_seconds']} s",
                flush=True,
            )
json.dump(out, open(REC / "check_ii.json", "w"), indent=1)
