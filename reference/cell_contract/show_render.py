"""Pictures for showing only (articles' figures), NOT for statistics: the toy room and camera of the checks at
256 x 192 pixels, each rendered once. Every number in docs/contract.md comes from the 32 x 24 runs.

  ref     the reference estimator (bolt.path_tracer)
  traced  every cell traced through the contract (render_field with all cells traced = K4 traced)
  field   K4's field mode, 16 x 64 bins a face (as check_field.py: 393,216 jittered rays a cell, 2^21 particles)
  mixed   the field mode with the fog-and-cube cell (1, 0, 1) traced (its exit field by Field.push, as check vi)
  diff    adds the per-pixel difference to the reference to the traced / field / mixed files

Output records/show_<name>.pt, a dict of float64 CPU tensors:
  img  (192, 256, 3)     the picture, linear radiance, rgb; row 0 = top of the picture
  cls  (192, 256, 4, 3)  its split into path classes: 0 never smoothed, 1 smoothed once, 2 twice, 3 three times or
                         more; cls.sum(2) == img
  spp  samples a pixel;  w, h  the resolution
  diff (192, 256, 3), diff_cls (192, 256, 4, 3)   (after 'diff'; not in show_ref) this picture minus the reference

Run:  python show_render.py ref|traced|field|mixed [spp];  python show_render.py diff"""

import sys
import time

import torch

from bolt import field, path_tracer, toy_room, world
from bolt.guard import G
from study import REC

W, H = 256, 192
cam = dict(toy_room.CAMERA, w=W, h=H)
which = sys.argv[1]
SPP = {"ref": 128, "traced": 32, "field": 64, "mixed": 48}.get(which, 0)
if len(sys.argv) > 2:
    SPP = int(sys.argv[2])
sc = toy_room.scene("full")


def save(name, r, spp):
    torch.save(
        dict(
            img=r["img"].reshape(H, W, 3).cpu(),
            cls=r["cls"].reshape(H, W, 4, 3).cpu(),
            spp=spp,
            w=W,
            h=H,
        ),
        REC / f"show_{name}.pt",
    )


t0 = time.perf_counter()
if which == "ref":
    save("ref", path_tracer.render(sc, cam, SPP, seed=901), SPP)
elif which == "traced":
    w = world.make_world(sc)
    save(
        "traced",
        field.render_field(w, None, cam, SPP, traced=range(len(w.cells)), seed=902),
        SPP,
    )
elif which in ("field", "mixed"):
    w = world.make_world(sc)
    fl = field.Field(w, 16, 64)
    T = w.idx[(1, 0, 1)]
    for ci in range(len(w.cells)):
        if which == "mixed" and ci == T:
            continue
        fl.build_field(ci, 2, 4)
    if which == "mixed":
        fl.pushed = {T: (2, 4)}
    fl.deposit_source(1 << 21, 5)
    fl.solve()
    print("field ready", round(time.perf_counter() - t0, 1), "s")
    save(
        which,
        field.render_field(
            w, fl, cam, SPP, traced=(T,) if which == "mixed" else (), seed=903
        ),
        SPP,
    )
elif which == "diff":
    R = torch.load(REC / "show_ref.pt")
    for name in ("traced", "field", "mixed"):
        X = torch.load(REC / f"show_{name}.pt")
        X["diff"], X["diff_cls"] = X["img"] - R["img"], X["cls"] - R["cls"]
        torch.save(X, REC / f"show_{name}.pt")
        print(
            name,
            "mean |diff| / mean ref:",
            float(X["diff"].abs().mean() / R["img"].mean()),
        )
print(which, SPP, "spp", round(time.perf_counter() - t0, 1), "s", "outside", G.outside)
