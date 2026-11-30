"""Operation counts of K4's field mode for ONE frame of the toy, from scratch, beside the all-traced renderer and the
reference path tracer at equal error. Counts only (never run time), all measured by the checks' counters:

  ray work      brute-force ray-primitive tests (a mesh counts its triangles; cells test only their own content, the
                reference tests the whole scene's list), and segments (cell-local nearest-hit queries);
  solve         multiply-adds: iterations x nnz x 3 channels;
  reads         field look-ups (one in-entry a read).

Error: the rms over pixels of the picture's error relative to the mean pixel (green channel). A traced estimator's
error at s samples a pixel is sigma_1 / sqrt(s) (sigma_1 measured from its runs); the field mode's is
sqrt(b^2 + sigma_1^2 / s), with b its bias (the cross-correlation estimate of check_field.py; classes 0 and 1 are
unbiased, so the picture's bias is that of classes >= 2). Equal error E: s = sigma_1^2 / E^2 (traced), and
s = sigma_1^2 / (E^2 - b^2) for the field mode (impossible when E <= b).

Inputs: records/check_field_P*_D*.json / .pt, records/check_i.json, records/check_i_pics.pt.
Run:  python counts_field.py      (seconds)"""

import json
import math

import torch

from bolt import toy_room
import study
from study import REC

cam = toy_room.CAMERA
npx = cam["w"] * cam["h"]
R = study.pooled_ref()
mean_g = float(R["img"][:, 1].mean())


def sigma1(run, spp):
    return float(torch.sqrt((run["se"][:, 1] ** 2).mean()) * math.sqrt(spp) / mean_g)


ci = json.load(open(REC / "check_i.json"))
Pi = torch.load(REC / "check_i_pics.pt")
paths = lambda name: npx * (
    4 * ci["spp"] if name == "REF_a" else ci["spp"]
)  # noqa: E731
per_path = {name: {k: v / paths(name) for k, v in ci["runs"][name]["counters"].items() if isinstance(v, (int, float))}
            for name in ("REF_a", "K4")}  # fmt: skip
traced = dict(tests=per_path["K4"]["tests"], sigma1=sigma1(Pi["K4"], ci["spp"]))
ref = dict(tests=per_path["REF_a"]["tests"], sigma1=sigma1(Pi["REF_a"], 4 * ci["spp"]))
targets = [0.04, 0.02, 0.01, 0.005]
out = dict(convention=__doc__.split("\n\n")[1], traced=traced, reference=ref, levels={})
for P, D in ((4, 16), (16, 64), (64, 256)):
    tag = f"P{P}_D{D}"
    j = json.load(open(REC / f"check_field_{tag}.json"))
    pt = torch.load(REC / f"check_field_{tag}.pt")
    s1 = sigma1(pt["runs"][0], j["spp_each"])
    b = j["cross"]["c23"]["bias_rms"]
    b_hi = j["cross"]["c23"]["bias_rms_2se"]
    it = j["solve"]["iterations"]
    madds = (it[0] + it[1] + 1) * j["solve"]["nnz"] * 3
    pp = j["render"]["per_path"]
    fixed = dict(build_tests=j["build"]["tests"], build_segments=j["build"]["seg"], build_walks=j["build"]["walks"],
                 deposit_tests=j["deposit"]["tests"], deposit_segments=j["deposit"]["seg"], particles=j["particles"],
                 solve_madds=madds, nnz=j["solve"]["nnz"], entries=j["solve"]["entries"],
                 memory_values=j["solve"]["nnz"] * 3 + 2 * j["solve"]["entries"] * 3)  # fmt: skip
    path = dict(tests=pp["tests"], segments=pp.get("seg", 0), reads=pp.get("reads", 0), q_trace=pp.get("q_trace", 0),
                q_sample=pp.get("q_sample", 0), q_connect=pp.get("q_connect", 0), handover=pp.get("handover", 0),
                handover_shadow=pp.get("handover_shadow", 0))  # fmt: skip
    eq = []
    for E in targets:
        row = dict(E=E)
        st = traced["sigma1"] ** 2 / E**2
        sr = ref["sigma1"] ** 2 / E**2
        row["traced"] = dict(spp=st, tests=npx * st * traced["tests"])
        row["reference"] = dict(spp=sr, tests=npx * sr * ref["tests"])
        if E > b:
            sf = s1**2 / (E**2 - b**2)
            row["field"] = dict(spp=sf, tests=fixed["build_tests"] + fixed["deposit_tests"] + npx * sf * path["tests"],
                                tests_per_frame_render=npx * sf * path["tests"], solve_madds=madds, reads=npx * sf * path["reads"],
                                reachable_with_2se_bias=E > b_hi)  # fmt: skip
        else:
            row["field"] = None
        eq.append(row)
    out["levels"][tag] = dict(
        sigma1=s1, bias=b, bias_2se=b_hi, fixed=fixed, per_path=path, equal_error=eq
    )
json.dump(out, open(REC / "counts_field.json", "w"), indent=1, default=float)

print(
    f"traced K4: {traced['tests']:.1f} tests a path, sigma_1 {traced['sigma1']*100:.0f} %;  reference: {ref['tests']:.1f} "
    f"tests a path, sigma_1 {ref['sigma1']*100:.0f} %"
)
for tag, L in out["levels"].items():
    f, p = L["fixed"], L["per_path"]
    print(
        f"[{tag}] build {f['build_walks']:.3g} walks, {f['build_segments']:.3g} segments, {f['build_tests']:.3g} tests; deposit "
        f"{f['particles']:.3g} particles, {f['deposit_tests']:.3g} tests; solve {f['solve_madds']:.3g} madds (nnz {f['nnz']:.3g}); "
        f"a path: {p['tests']:.1f} tests, {p['segments']:.2f} segments, {p['reads']:.3f} reads; sigma_1 {L['sigma1']*100:.0f} %, "
        f"bias {L['bias']*100:.2f} % (2se {L['bias_2se']*100:.2f} %)"
    )
    for row in L["equal_error"]:
        fl = row["field"]
        fs = (
            f"field {fl['spp']:.3g} spp, {fl['tests']:.3g} tests + {fl['solve_madds']:.3g} madds + {fl['reads']:.3g} reads"
            if fl
            else "field: below its bias floor"
        )
        print(
            f"   E {row['E']*100:.1f} %: {fs} | traced {row['traced']['spp']:.3g} spp, {row['traced']['tests']:.3g} tests | "
            f"reference {row['reference']['spp']:.3g} spp, {row['reference']['tests']:.3g} tests"
        )
