"""Mixed field mode: one object's cell switched to traced, the rest field (bolt.field), at one level.

T = (1, 0, 1), the fog cell holding the grey cube, in the middle of the picture.

Stage 'solve':
  (c) all field: every cell's field form built (hashed), source by deposit (seed 5), solve.
  (a) T traced: the field forms of every OTHER cell built again (hashed: must equal (c)'s bit for bit); T has none.
      T still answers `deposit` (its share of the source) and gives its exit field from its in-field by pushing the
      in-field through its own walk on demand (Field.push: the same lattice and seed as a build, no stored form).
      The source must come out bit-identical; the solution equal to (c)'s up to the order of summation.
  Energy: the alternative where T's exit light re-enters the field only at its next smoothing event elsewhere
      (Field.solve_next_event_variant): the identity uN + r = u, the share of the field it leaves out, and what the
      picture loses (two renders with the same seed differ only by the reads).
Stage 'render':
  (a) two renders (seeds 11, 12) against the reference halves (as check_field.py for (c));
  (a) - (c) with matched random numbers (keyed Russian roulette): only paths that meet a handle of T change; the
      pixels whose paths never do must be bit-identical;
  (b) all traced through the same renderer (render_field with every cell traced), one render.

Run:  python check_field_mixed.py solve [P D];  python check_field_mixed.py render [P D]   (~2 min each)
"""

import json
import sys
import time

import torch

from bolt import analysis, field, toy_room, world
from bolt.guard import G
import study
from study import REC

STAGE = sys.argv[1]
P, D = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (4, 16)
LAT = {(4, 16): (4, 8), (16, 64): (2, 4), (64, 256): (1, 2)}[(P, D)]
TKEY = (1, 0, 1)
cam = toy_room.CAMERA
npx = cam["w"] * cam["h"]
sc = toy_room.scene("full")
tag = f"P{P}_D{D}"
rec = str(REC / f"check_field_mixed_{tag}")


def setup(traced_key=None):
    w = world.make_world(sc)
    fl = field.Field(w, P, D)
    T = w.idx[TKEY]
    G.reset()
    t0 = time.perf_counter()
    for ci in range(len(w.cells)):
        if traced_key is not None and ci == T:
            continue
        fl.build_field(ci, *LAT)
    tb = time.perf_counter() - t0
    if traced_key is not None:
        fl.pushed = {T: LAT}
    fl.deposit_source(1 << 21, 5)
    G.reset()
    t0 = time.perf_counter()
    fl.solve()
    return (
        w,
        fl,
        T,
        dict(
            build_s=round(tb, 1),
            solve_s=round(time.perf_counter() - t0, 1),
            solve_counters=G.snapshot(),
        ),
    )


if STAGE == "solve":
    wc, flc, T, ic = setup()
    wa, fla, _, ia = setup(TKEY)
    hc = {str(wc.cells[ci].key): flc.field_hash(ci) for ci in flc.F}
    ha = {str(wa.cells[ci].key): fla.field_hash(ci) for ci in fla.F}
    same = {k: hc[k] == ha[k] for k in ha}
    b_same = bool(torch.equal(flc.b1, fla.b1) and torch.equal(flc.b2, fla.b2))
    du = max(
        float((fla.u1_out - flc.u1_out).abs().max() / flc.u1_out.abs().max()),
        float((fla.u2_out - flc.u2_out).abs().max() / flc.u2_out.abs().max()),
    )
    # T's exit field in (a) (pushed) against (c) (stored form)
    dT = float((fla.u2_out[T] - flc.u2_out[T]).abs().max() / flc.u2_out[T].abs().max())
    # energy: re-entry at T's exit (the field) against re-entry only at the next smoothing event elsewhere
    u_tot = flc.u1_out + flc.u2_out
    uN, r = flc.solve_next_event_variant(T)
    ident = float((uN + r - u_tot).abs().max() / u_tot.abs().max())
    share_r = float(r.sum() / u_tot.sum())
    share_r_T = float(r[T].sum() / u_tot.sum())
    # what the picture loses under the alternative: same seed, reads of (H u) against reads of (H uN)
    keep = (flc.u1_in, flc.u2_in)
    r_full = field.render_field(wc, flc, cam, 1024, seed=31)
    flc.u1_in, flc.u2_in = torch.zeros_like(keep[0]), flc.handover(uN)
    r_N = field.render_field(wc, flc, cam, 1024, seed=31)
    flc.u1_in, flc.u2_in = torch.zeros_like(keep[0]), flc.handover(r)
    r_r = field.render_field(wc, flc, cam, 1024, seed=31)
    flc.u1_in, flc.u2_in = torch.zeros_like(keep[0]), torch.zeros_like(keep[0])
    r_0 = field.render_field(
        wc, flc, cam, 1024, seed=31
    )  # the reads' u-independent part (NEE, chains inside)
    flc.u1_in, flc.u2_in = keep
    c23 = lambda x: float((x["cls"][:, 2] + x["cls"][:, 3]).sum())  # noqa: E731
    C0 = c23(r_0)
    loss = dict(c23_field=c23(r_full), c23_variant=c23(r_N), c23_zero_field=C0, read_of_r=c23(r_r) - C0,
                c23_loss_rel=c23(r_N) / c23(r_full) - 1, picture_loss_rel=float(r_N["img"].sum() / r_full["img"].sum() - 1),
                read_of_r_rel=(c23(r_r) - C0) / c23(r_full),
                linearity_residual=((c23(r_full) - C0) - (c23(r_N) - C0) - (c23(r_r) - C0)) / c23(r_full))  # fmt: skip
    out = dict(
        T=str(TKEY),
        level=tag,
        hashes_c=hc,
        hashes_a=ha,
        other_cells_identical=all(same.values()),
        n_compared=len(same),
        T_has_field_form_in_a=T in fla.F,
        source_bit_identical=b_same,
        solution_max_rel_diff=du,
        T_exit_field_max_rel_diff=dT,
        info_c=ic,
        info_a=ia,
        energy=dict(
            identity_residual=ident,
            share_of_field_left_out=share_r,
            share_at_T_exits=share_r_T,
            picture=loss,
        ),
    )
    json.dump(out, open(rec + "_solve.json", "w"), indent=1, default=float)
    torch.save(
        dict(
            c=(flc.u1_in.cpu(), flc.u2_in.cpu()), a=(fla.u1_in.cpu(), fla.u2_in.cpu())
        ),
        rec + "_u.pt",
    )
    print(
        json.dumps(
            {k: v for k, v in out.items() if not k.startswith("hashes")},
            indent=1,
            default=float,
        )
    )
else:
    R = study.pooled_ref()
    RA, RB = study.ref_halves()
    U = torch.load(rec + "_u.pt")
    w = world.make_world(sc)
    fl = field.Field(w, P, D)
    T = w.idx[TKEY]

    def use(which):
        fl.u1_in, fl.u2_in = (x.to(G.dev) for x in U[which])

    res = {}
    use("a")
    runs = []
    for seed in (11, 12):
        G.reset()
        t0 = time.perf_counter()
        runs.append(field.render_field(w, fl, cam, 4096, traced=(T,), seed=seed))
        res.setdefault("a_seconds", []).append(round(time.perf_counter() - t0, 1))
        res.setdefault("a_outside", []).append(G.outside)
    both = analysis.pool([(runs[0], 4096), (runs[1], 4096)])
    res["a_total"] = float(both["img"].sum() / R["img"].sum() - 1)
    res["a_total_se"] = float(
        torch.sqrt((both["se_sum"] ** 2).sum() + (R["se_sum"] ** 2).sum())
        / R["img"].sum()
    )
    res["a_per_class"] = analysis.per_class(both, R)
    cr = analysis.cross_character(
        runs[0], runs[1], RA, RB, cam["w"], cam["h"], part="c23"
    )
    res["a_cross_c23"] = {k: v for k, v in cr.items() if k != "map"}
    # matched (a) - (c)
    m = {}
    for which, tr in (("c", ()), ("a", (T,))):
        use(which)
        m[which] = field.render_field(
            w,
            fl,
            cam,
            2048,
            traced=tr,
            seed=7,
            matched=True,
            matched_rr=True,
            tag_first=True,
        )
    d = m["a"]["cls"] - m["c"]["cls"]
    ident_pix = d.abs().sum((1, 2)) == 0
    res["matched_a_minus_c"] = dict(
        per_class=[float(d[:, k].sum() / m["c"]["cls"][:, k].sum()) for k in range(4)],
        total=float(d.sum() / m["c"]["cls"].sum()),
        pixels_bit_identical=int(ident_pix.sum()), pixels=npx,
        by_first_cell_change={str(w.cells[ci].key): float((m["a"]["c23_by_first_cell"][ci] - m["c"]["c23_by_first_cell"][ci]).sum())
                              for ci in range(len(w.cells)) if float((m["a"]["c23_by_first_cell"][ci] - m["c"]["c23_by_first_cell"][ci]).abs().sum()) > 0},
        c23_by_first_cell_c={str(w.cells[ci].key): float(m["c"]["c23_by_first_cell"][ci].sum()) for ci in range(len(w.cells))})  # fmt: skip
    # (b) all traced through the same renderer
    G.reset()
    t0 = time.perf_counter()
    rb = field.render_field(w, None, cam, 1024, traced=range(len(w.cells)), seed=13)
    res["b"] = dict(seconds=round(time.perf_counter() - t0, 1), outside=G.outside, total=float(rb["img"].sum() / R["img"].sum() - 1),
                    total_se=float(torch.sqrt((rb["se_sum"] ** 2).sum() + (R["se_sum"] ** 2).sum()) / R["img"].sum()),
                    per_class=analysis.per_class(rb, R))  # fmt: skip
    json.dump(res, open(rec + "_render.json", "w"), indent=1, default=float)
    torch.save(dict(a=both, a_map=cr["map"], matched=m, b=rb), rec + "_render.pt")
    print(json.dumps(res, indent=1, default=float))
