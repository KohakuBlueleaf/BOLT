"""The reference for the 'thin' variant of the room: every wall 1 micrometre (instead of 1 mm) inside the room's outer
cell faces, everything else unchanged. It separates the field mode's leak through the gap behind a wall (light spread
uniformly over a bin also lands behind the wall) from its other errors. Two independent runs of 8192 spp.

Run:  python check_ref_thin.py      (about 2.5 minutes)"""

import torch

from bolt import path_tracer, toy_room
from study import REC

sc = toy_room.scene("full", epsw=1e-6)
A = path_tracer.render(sc, toy_room.CAMERA, 8192, seed=601)
B = path_tracer.render(sc, toy_room.CAMERA, 8192, seed=602)
keep = lambda r: {
    k: r[k].cpu() for k in ("img", "se", "cls", "cls_se", "se_sum", "cls_se_sum")
}  # noqa: E731
torch.save(dict(A=keep(A), B=keep(B), spp=8192), REC / "ref_thin.pt")
print(
    "thin reference: total",
    float(A["img"].sum()),
    float(B["img"].sum()),
    "classes",
    (A["cls"].sum((0, 2)) / A["cls"].sum()).tolist(),
)
