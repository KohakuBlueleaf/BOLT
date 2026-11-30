"""Check (iv-b): K4's partition of paths by the smoothing event, in exact linear algebra (float64, no sampling).

A chain of cells with discrete interface states (m states a face and direction; light leaving cell c through its
right face enters cell c + 1 through its left face; the chain's two ends are sinks). Each cell's operator is split
into its SHARP part M^S (pieces with no smoothing event inside: free passage, mirror, glass branches) and its
smoothing parts M^(j) (pieces with exactly j smoothing events inside), and likewise its emission s^S, s^(j).
Every quantity is resolved by path class (number of smoothing events of the whole path) with a generating
function: M(l) = M^S + sum_j l^j M^(j); the class-k part of y(l) = (I - M(l) H)^-1 s(l) is the coefficient of l^k
(FFT on a circle).

Compared, per class, for the pixel (a functional on the out-light of the last cell):
  exact      y = (I - M H)^-1 s
  K4         y0 = (I - M^S H)^-1 s^S  (light never smoothed: rays)
             u  = (I - M H)^-1 (M^R H y0 + s^R)  (light smoothed at least once: the field, through EVERY cell's full M)
  break A    the per-cell label, field form = M^R only: smoothed light cannot cross a sharp cell between two
             smoothing events (the camera end still reads through sharp cells)
  break B    the per-cell label at the read: at a sharp cell the read takes the cell's own field out-light AND follows
             the ray through it (double count)
  break C    one cell (the glass) labelled sharp in its ray form but smoothing in its field form: its glass branches
             carry never-smoothed light both as rays and as a deposit into the field

Run:  python3 check_iv_linear.py      (numpy only; < 1 s)"""

import json

import numpy as np
from study import REC

rng = np.random.default_rng(3)
m = 8  # states a face and direction
KINDS = [
    "lamp",
    "empty",
    "diffuse",
    "empty",
    "mirror_half",
    "glass",
    "box",
    "empty",
    "diffuse",
    "empty",
]
nc = len(KINDS)
JMAX = 6  # smoothing events inside one cell resolved up to this count (the box's series is cut at a residual < 1e-12)


def perm():
    return rng.permutation(m)


def P_(p, w):
    A = np.zeros((m, m))
    A[p, np.arange(m)] = w
    return A


def cell(kind):
    """Blocks [out side][in side] (side 0 = left, 1 = right) of M^S and M^(j), and s^S, s^(j) (per out side)."""
    Z = np.zeros((m, m))
    MS = [[Z.copy(), Z.copy()], [Z.copy(), Z.copy()]]
    MJ = {j: [[Z.copy(), Z.copy()], [Z.copy(), Z.copy()]] for j in range(1, JMAX + 1)}
    sS = [np.zeros(m), np.zeros(m)]
    sJ = {j: [np.zeros(m), np.zeros(m)] for j in range(1, JMAX + 1)}
    I = np.eye(m)
    if kind == "empty":
        MS[1][0], MS[0][1] = I.copy(), I.copy()
    elif kind in ("diffuse", "lamp", "box"):
        a = rng.uniform(0.3, 0.6, m)  # covered fraction of each in-state
        MS[1][0], MS[0][1] = np.diag(1 - a), np.diag(
            1 - a
        )  # rays that miss the object pass
        rho = 0.7
        beta = (
            0.5 if kind == "box" else 0.0
        )  # chance a scattered ray meets the object again inside the cell
        u = rng.uniform(0.5, 1.5, m)
        u /= u.sum()
        for j in range(1, JMAX + 1):
            g = (
                rho**j * beta ** (j - 1) * (1 - beta)
            )  # exactly j bounces inside, then out
            for so in (0, 1):
                for si in (0, 1):
                    MJ[j][so][si] = 0.5 * g * np.outer(u, a)
        if kind == "lamp":
            Le = rng.uniform(0.5, 1.0, m)
            sS = [Le.copy(), Le.copy()]  # emitted straight out (no smoothing event)
            for j in range(
                1, JMAX + 1
            ):  # emission that hit the lamp's housing first (j smoothing events)
                g = 0.3 * 0.7**j * 0.5 ** (j - 1)
                sJ[j] = [g * u * Le.sum() / m, g * u * Le.sum() / m]
    elif kind == "mirror_half":
        c = rng.uniform(0.3, 0.7, m)  # part of each state that meets the mirror
        MS[0][0] = P_(perm(), 0.9 * c)
        MS[1][1] = P_(perm(), 0.9 * c)
        MS[1][0], MS[0][1] = np.diag(1 - c), np.diag(1 - c)
    elif kind == "glass":
        F = rng.uniform(0.04, 0.3, m)
        MS[0][0] = P_(perm(), F)
        MS[1][0] = P_(perm(), 1 - F)
        MS[1][1] = P_(perm(), F)
        MS[0][1] = P_(perm(), 1 - F)
    return MS, MJ, sS, sJ


cells = [cell(k) for k in KINDS]
n = nc * 2 * m  # out-states (and in-states) of all cells: index (c, side, j)


def oi(c, side):
    return slice((c * 2 + side) * m, (c * 2 + side + 1) * m)


def assemble(sel_S=True, sel_J=None, lam=1.0, glass_as_smooth=False):
    """M(lam) (rows: out-states, columns: in-states) and s(lam)."""
    M = np.zeros((n, n), dtype=complex)
    s = np.zeros(n, dtype=complex)
    for c, (MS, MJ, sS, sJ) in enumerate(cells):
        for so in (0, 1):
            if sel_S:
                s[oi(c, so)] += sS[so]
            for j in range(1, JMAX + 1):
                if sel_J is None or j in sel_J:
                    s[oi(c, so)] += lam**j * sJ[j][so]
            for si in (0, 1):
                if sel_S:
                    M[oi(c, so), oi(c, si)] += MS[so][si]
                for j in range(1, JMAX + 1):
                    if sel_J is None or j in sel_J:
                        M[oi(c, so), oi(c, si)] += lam**j * MJ[j][so][si]
    return M, s


H = np.zeros((n, n))  # in-state <- out-state
for c in range(nc):
    if c + 1 < nc:
        H[oi(c + 1, 0), oi(c, 1)] = np.eye(m)
    if c - 1 >= 0:
        H[oi(c - 1, 1), oi(c, 0)] = np.eye(m)
psi = np.zeros(n)
psi[oi(nc - 1, 1)] = rng.uniform(
    0.5, 1.0, m
)  # the camera looks at what leaves the last cell to the right
Id = np.eye(n)


def parts(lam):
    """Every quantity at one value of the class variable."""
    MS, sS = assemble(True, set(), lam)
    MR, sR = assemble(False, None, lam)
    M, s = MS + MR, sS + sR
    y = np.linalg.solve(Id - M @ H, s)
    y0 = np.linalg.solve(Id - MS @ H, sS)
    u = np.linalg.solve(Id - M @ H, MR @ H @ y0 + sR)
    # break A: field carries only M^R; the camera end reads through sharp cells
    v = np.linalg.solve(Id - MR @ H, MR @ H @ y0 + sR)
    uA = np.linalg.solve(Id - MS @ H, v)
    # break B: the read at a sharp cell takes its own field out-light and also follows the ray through it
    uB = u + MS @ H @ u
    # break C: the glass cell's sharp branches also deposited into the field as if smoothing (lam^1)
    gi = KINDS.index("glass")
    MG = np.zeros((n, n), dtype=complex)
    for so in (0, 1):
        for si in (0, 1):
            MG[oi(gi, so), oi(gi, si)] = cells[gi][0][so][si]
    uC = np.linalg.solve(Id - M @ H, (MR + lam * MG) @ H @ y0 + sR)
    return dict(exact=psi @ y, K4=psi @ (y0 + u), K4_y0=psi @ y0, K4_u=psi @ u, A=psi @ (y0 + uA),
                B=psi @ (y0 + uB), C=psi @ (y0 + uC), resid=np.abs(y0 + u - y).max())  # fmt: skip


NF, R = 64, 0.5
vals = [parts(R * np.exp(2j * np.pi * k / NF)) for k in range(NF)]
keys = ["exact", "K4", "K4_y0", "K4_u", "A", "B", "C"]
cls = {}
for k in keys:
    f = np.array([v[k] for v in vals])
    c = np.fft.fft(f) / NF / R ** np.arange(NF)
    cls[k] = c.real[:8]
full = parts(1.0)
out = dict(kinds=KINDS, m=m, totals={k: float(np.real(full[k])) for k in keys}, resid_y=float(full["resid"]),
           classes={k: [float(x) for x in cls[k]] for k in keys})  # fmt: skip
print(
    f"exact pixel {out['totals']['exact']:.12f}; K4 (y0 + u) {out['totals']['K4']:.12f}; max |y0 + u - y| over all "
    f"interface states {out['resid_y']:.2e}"
)
print("class:          " + "".join(f"{k:>12d}" for k in range(6)) + "      >= 6")
for k in keys:
    c = cls[k]
    tail = out["totals"][k] - c[:6].sum()
    print(f"{k:14s}  " + "".join(f"{x:12.6f}" for x in c[:6]) + f"  {tail:10.6f}")
for k in ("A", "B", "C"):
    print(
        f"break {k}: total {out['totals'][k]:.6f} vs exact {out['totals']['exact']:.6f} "
        f"({(out['totals'][k] / out['totals']['exact'] - 1) * 100:+.2f}%)"
    )
json.dump(out, open(REC / "check_iv_linear.json", "w"), indent=1)
