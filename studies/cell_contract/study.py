"""Where the cell-contract study keeps its records and figures, and the pooled reference its checks compare with.

Records go to records/ and figures to out/ beside this file (both are local and not part of the repository).
"""

from pathlib import Path

import torch

from bolt.analysis import _pool

HERE = Path(__file__).resolve().parent
REC = HERE / "records"
OUT = HERE / "out"
REC.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)


def pooled_ref(variant="full"):
    """All reference runs of check (i) pooled: REF_a 8192, REF_b 2048, six null runs 2048 (22,528 spp); 'thin': both
    runs of check_ref_thin.py."""
    if variant == "thin":
        T = torch.load(REC / "ref_thin.pt")
        return _pool([(T["A"], T["spp"]), (T["B"], T["spp"])])
    P = torch.load(REC / "check_i_pics.pt")
    rf = [(P["REF_a"], 8192), (P["REF_b"], 2048)] + [
        (torch.load(REC / f"check_i_null_{i}.pt"), 2048) for i in range(6)
    ]
    N = sum(n for _, n in rf)
    out = {k: sum(r[k] * n for r, n in rf) / N for k in ("img", "cls")}
    out["se"] = torch.sqrt(sum((r["se"] * n) ** 2 for r, n in rf)) / N
    out["cls_se"] = torch.sqrt(sum((r["cls_se"] * n) ** 2 for r, n in rf)) / N
    out["spp"] = N
    return out


def ref_halves(variant="full"):
    """Two independent reference estimates: REF_a (8192 spp) and REF_b + the six null runs (14,336 spp); for the
    'thin' room (walls 1 micrometre inside the outer faces) the two runs of check_ref_thin.py.
    """
    if variant == "thin":
        T = torch.load(REC / "ref_thin.pt")
        return _pool([(T["A"], T["spp"])]), _pool([(T["B"], T["spp"])])
    P = torch.load(REC / "check_i_pics.pt")
    A = _pool([(P["REF_a"], 8192)])
    B = _pool(
        [(P["REF_b"], 2048)]
        + [(torch.load(REC / f"check_i_null_{i}.pt"), 2048) for i in range(6)]
    )
    return A, B
