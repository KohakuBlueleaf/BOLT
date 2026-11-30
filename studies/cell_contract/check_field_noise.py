"""The field's own Monte Carlo parts, separated from its representation error, at one level.

The camera paths of render_field do not depend on the field (reads draw no random numbers), so two renders with the
same seed and two different fields differ ONLY by what the reads take from the two fields: the comparison is matched
path by path. Three fields: base (deposit seed 5, the cells' build seeds), a second deposit seed (6; same field forms),
a second build seed for every cell (same deposit seed). The difference pictures give the size, the class split and
the correlation length of the error that the field's Monte Carlo parts (2^21 particles; the lattice-walk choices at
smoothing events) put into the picture.

Run:  python check_field_noise.py P D [spp]   (about 1.5 minutes)"""

import json
import math
import sys

import torch

from bolt import analysis, field, toy_room, world
import study
from study import REC

P, D = int(sys.argv[1]), int(sys.argv[2])
SPP = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
LAT = {(4, 16): (4, 8), (16, 64): (2, 4), (64, 256): (1, 2)}[(P, D)]
cam = toy_room.CAMERA
sc = toy_room.scene("full")
R = study.pooled_ref()


def make(build_tag, dep_seed):
    w = world.make_world(sc)
    fl = field.Field(w, P, D)
    orig = field.cell_seed
    field.cell_seed = lambda key, t=0: orig(key, build_tag)
    try:
        for ci in range(len(w.cells)):
            fl.build_field(ci, *LAT)
    finally:
        field.cell_seed = orig
    fl.deposit_source(1 << 21, dep_seed)
    fl.solve()
    return w, fl, field.render_field(w, fl, cam, SPP, seed=21)


def diff_char(a, b, rmax=8):
    h, wd = cam["h"], cam["w"]
    m = R["img"][:, 1].mean()
    out = {}
    for part, f in (
        ("c23", lambda x: x["cls"][:, 2, 1] + x["cls"][:, 3, 1]),
        ("img", lambda x: x["img"][:, 1]),
    ):
        d = ((f(a) - f(b)) / m).reshape(h, wd)
        d0 = d - d.mean()
        var = float((d0 * d0).mean())
        C = {}
        for dy in range(-rmax, rmax + 1):
            for dx in range(-rmax, rmax + 1):
                r = math.hypot(dx, dy)
                if r == 0 or r > rmax:
                    continue
                a1 = d0[max(0, dy) : h + min(0, dy), max(0, dx) : wd + min(0, dx)]
                a2 = d0[max(0, -dy) : h + min(0, -dy), max(0, -dx) : wd + min(0, -dx)]
                C.setdefault(round(r), []).append(float((a1 * a2).mean()))
        rs = sorted(C)
        cr = [sum(C[r]) / len(C[r]) / var for r in rs]
        ell, pr, pc = float("nan"), 0, 1.0
        for r, c in zip(rs, cr):
            if c < math.exp(-1):
                ell = pr + (pc - math.exp(-1)) / (pc - c) * (r - pr)
                break
            pr, pc = r, c
        out[part] = dict(
            rms=math.sqrt(var),
            mean=float(d.mean()),
            C={int(r): round(c, 3) for r, c in zip(rs, cr)},
            corr_len_px=ell,
        )
    out["per_class"] = [
        float(a["cls"][:, k].sum() / b["cls"][:, k].sum() - 1) for k in range(4)
    ]
    return out


_, _, base = make(0, 5)
_, _, dep = make(0, 6)
_, _, bld = make(3, 5)
res = dict(
    P=P,
    D=D,
    spp=SPP,
    second_deposit=diff_char(dep, base),
    second_build=diff_char(bld, base),
    base_per_class=analysis.per_class(base, R),
)
json.dump(res, open(REC / f"check_field_noise_P{P}_D{D}.json", "w"), indent=1)
torch.save(dict(base=base, dep=dep, bld=bld), REC / f"check_field_noise_P{P}_D{D}.pt")
for k in ("second_deposit", "second_build"):
    x = res[k]
    print(
        f"[P{P}_D{D}] {k}: per class "
        + " ".join(f"{v*100:+.3f}%" for v in x["per_class"])
    )
    for part in ("c23", "img"):
        y = x[part]
        print(
            f"    {part}: rms {y['rms']*100:.3f} % of the mean pixel, mean {y['mean']*100:+.3f} %, corr. length {y['corr_len_px']:.2f} px, C {y['C']}"
        )
