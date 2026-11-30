"""Field mode of K4, end to end in 3D, one refinement level per run (bolt.field).

  1. every cell's field form F_c = P_h M_c P_h from a fixed lattice pushed through the cell's own walk (393,216 rays a
     cell at every level), hashed;
  2. the source b by deposit (2^21 lamp-end particles), the solve u1 = F0 H u1 + b1, u2 = F H u2 + F1 H u1 + b2;
  3. the picture: class 0 by rays, class 1 by NEE at the first handle (plus the chain), classes >= 2 by read(h);
     two independent renders (seeds 11, 12) against two independent halves of the reference (8192 / 14,336 spp):
     total and per class (both renders pooled, against the whole reference), and the bias part of the error map by
     cross-correlation (bolt.analysis: no noise model needed), its correlation length.
Control: the traced K4 runs of check (i) (seeds 303, 909) through the same analysis.

Run:  python check_field.py P D [spp [lp,ld log2N]]   (P D: 4 16 | 16 64 | 64 256 | 1 1 | 1 4; about 2
      minutes; the optional pair builds with a denser lattice and more particles)
      ROOM=thin python check_field.py P D   the same on the room with its walls 1 micrometre inside the outer faces
      (run check_ref_thin.py first)"""

import json
import os
import sys
import time

import torch

from bolt import analysis, field, toy_room, world
from bolt.guard import G
import study
from study import REC

P, D = int(sys.argv[1]), int(sys.argv[2])
SPP = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
LAT = {
    (1, 1): (8, 8),
    (1, 4): (8, 8),
    (4, 16): (4, 8),
    (16, 64): (2, 4),
    (64, 256): (1, 2),
}[(P, D)]
NPART = 1 << 21
SUFFIX = ""
if len(sys.argv) > 5:  # a denser build: lattice "lp,ld" and log2 of the particle count
    LAT = tuple(int(x) for x in sys.argv[4].split(","))
    NPART = 1 << int(sys.argv[5])
    SUFFIX = f"_L{LAT[0]}x{LAT[1]}_N{sys.argv[5]}"
VARIANT = os.environ.get(
    "ROOM", "full"
)  # 'thin': walls 1 micrometre (not 1 mm) inside the outer faces
cam = toy_room.CAMERA
npx = cam["w"] * cam["h"]
sc = toy_room.scene("full", epsw=1e-6 if VARIANT == "thin" else None)
R = study.pooled_ref(VARIANT)
RA, RB = study.ref_halves(VARIANT)

w = world.make_world(sc)
fl = field.Field(w, P, D)
G.reset()
t0 = time.perf_counter()
for ci in range(len(w.cells)):
    fl.build_field(ci, *LAT)
snap_b, tb = G.snapshot(), time.perf_counter() - t0
hashes = {str(w.cells[ci].key): fl.field_hash(ci) for ci in fl.F}
G.reset()
t0 = time.perf_counter()
fl.deposit_source(NPART, 5)
snap_d, td = G.snapshot(), time.perf_counter() - t0
t0 = time.perf_counter()
fl.solve()
ts = time.perf_counter() - t0
nnz = sum(len(F["rows"]) for F in fl.F.values())
runs = []
for seed in (11, 12):
    G.reset()
    t0 = time.perf_counter()
    r = field.render_field(w, fl, cam, SPP, seed=seed)
    runs.append((r, G.snapshot(), time.perf_counter() - t0))
both = analysis.pool([(runs[0][0], SPP), (runs[1][0], SPP)])
tot = float(both["img"].sum() / R["img"].sum() - 1)
tot_se = float(
    torch.sqrt((both["se_sum"] ** 2).sum() + (R["se_sum"] ** 2).sum()) / R["img"].sum()
)
cross = {
    part: analysis.cross_character(
        runs[0][0], runs[1][0], RA, RB, cam["w"], cam["h"], part=part
    )
    for part in ("c23", "img")
}

Pi = torch.load(REC / "check_i_pics.pt")
ctrl = {part: analysis.cross_character(Pi["K4"], torch.load(REC / "check_i_k4_seed909.pt"), RA, RB, cam["w"], cam["h"], part=part)
        for part in ("c23", "img")} if VARIANT == "full" else {}  # fmt: skip

snap_r = runs[0][1]
out = dict(P=P, D=D, spp_each=SPP, renders=2, lattice=LAT, rays_per_cell=fl.counts[0]["rays"], particles=NPART, ref_spp=R["spp"],
           build=dict(seconds=round(tb, 1), outside=snap_b["outside"], tests=snap_b["tests"], seg=snap_b.get("seg", 0),
                      walks=snap_b.get("q_walk", 0), nnz=nnz, per_cell={str(w.cells[ci].key): fl.counts[ci] for ci in fl.F}),
           hashes=hashes,
           deposit=dict(seconds=round(td, 1), outside=snap_d["outside"], tests=snap_d["tests"], seg=snap_d.get("seg", 0),
                        counters=snap_d, b1=float(fl.b1.sum()), b2=float(fl.b2.sum())),
           solve=dict(seconds=round(ts, 2), iterations=fl.iters, nnz=nnz, entries=fl.nc * fl.nb,
                      u1_out=float(fl.u1_out.sum()), u2_out=float(fl.u2_out.sum())),
           render=dict(seconds=[round(x[2], 1) for x in runs], outside=[x[1]["outside"] for x in runs],
                       per_path={k: v / (npx * SPP) for k, v in snap_r.items()}),
           total=tot, total_se=tot_se, per_class=analysis.per_class(both, R),
           cross={k: {kk: vv for kk, vv in v.items() if kk != "map"} for k, v in cross.items()},
           control_traced={k: {kk: vv for kk, vv in v.items() if kk != "map"} for k, v in ctrl.items()})  # fmt: skip
tag = f"P{P}_D{D}{SUFFIX}" + ("_thin" if VARIANT == "thin" else "")
json.dump(out, open(REC / f"check_field_{tag}.json", "w"), indent=1, default=float)
torch.save(
    dict(
        field=both,
        runs=[x[0] for x in runs],
        map_c23=cross["c23"]["map"],
        map_img=cross["img"]["map"],
        ctrl_map_c23=ctrl["c23"]["map"] if ctrl else None,
        u1_in=fl.u1_in.cpu(),
        u2_in=fl.u2_in.cpu(),
    ),
    REC / f"check_field_{tag}.pt",
)
print(
    f"[{tag}] build {tb:.1f}s ({out['build']['walks']} walks, {snap_b.get('seg', 0)} segments, nnz {nnz}, outside "
    f"{snap_b['outside']}); deposit {td:.1f}s; solve {ts:.2f}s it {fl.iters}; render {[x[2] for x in runs]} s, outside "
    f"{[x[1]['outside'] for x in runs]}"
)
print(f"  total {tot*100:+.3f} +- {tot_se*100:.3f} %  ({2*SPP} spp against {R['spp']})")
for k, c in enumerate(out["per_class"]):
    print(
        f"  class {k}: {c['rel']*100:+.3f} +- {c['rel_se']*100:.3f} %  (share {c['share']:.3f})"
    )
for nm, X in (("field", cross), ("control traced", ctrl)):
    for part, y in X.items():
        print(
            f"  {nm} {part}: bias rms {y['bias_rms']*100:.2f} % (var {y['bias_var']:.2e} +- {y['bias_var_se']:.1e}; "
            f"2se bound {y['bias_rms_2se']*100:.2f} %), noise rms {y['noise_rms_a']*100:.2f}/{y['noise_rms_b']*100:.2f} %, "
            f"corr. length {y['corr_len_px']:.2f} px, C {y['C']}"
        )
