"""The drawing of docs/contract.md: out/contract.png (the recommended contract: what crosses a cell's boundary, who
answers what).
Run:  python figs.py"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from study import OUT  # noqa: E402

INK, INK2, MUTED, SURF = "#22221f", "#5b5a52", "#8a897f", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": MUTED,
        "text.color": INK,
    }
)


def arrow(ax, a, b, color, lw=1.8, style="-|>", ls="-"):
    ax.add_patch(
        mp.FancyArrowPatch(
            a, b, arrowstyle=style, mutation_scale=12, color=color, lw=lw, linestyle=ls
        )
    )


def contract():
    fig, ax = plt.subplots(figsize=(12.3, 6.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.set_xlim(0, 12.3)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    # the cell
    x0, y0, s = 2.6, 1.0, 4.4
    ax.add_patch(mp.Rectangle((x0, y0), s, s, fill=False, ec=INK, lw=2.2))
    for i in range(1, 8):  # face bins (the field form lives here)
        for xa, ya, xb, yb in (
            (x0 + i * s / 8, y0, x0 + i * s / 8, y0 + 0.12),
            (x0 + i * s / 8, y0 + s, x0 + i * s / 8, y0 + s - 0.12),
            (x0, y0 + i * s / 8, x0 + 0.12, y0 + i * s / 8),
            (x0 + s, y0 + i * s / 8, x0 + s - 0.12, y0 + i * s / 8),
        ):
            ax.plot([xa, xb], [ya, yb], color=AQUA, lw=1.4)
    ax.text(
        x0 - 0.05,
        y0 + s + 0.22,
        "cell c: content hidden\n(mesh, formula, medium, table, network ...)",
        ha="left",
        color=INK2,
        fontsize=9.5,
    )
    # contents
    ax.add_patch(
        mp.Rectangle(
            (x0 + 2.75, y0 + 0.55), 1.2, 0.9, fc="#d9d8d2", ec=MUTED, hatch="///", lw=1
        )
    )
    ax.text(
        x0 + 3.35, y0 + 0.3, "diffuse surface", ha="center", fontsize=8.5, color=INK2
    )
    ax.plot([x0 + 1.0, x0 + 2.0], [y0 + 3.6, y0 + 2.8], color=INK, lw=3)
    ax.text(x0 + 0.65, y0 + 3.8, "mirror", fontsize=8.5, color=INK2)
    ax.add_patch(mp.Circle((x0 + 3.4, y0 + 3.3), 0.45, fc="#e9f2fc", ec=BLUE, lw=1.2))
    ax.text(
        x0 + 3.4, y0 + 3.3, "glass", ha="center", va="center", fontsize=8, color=INK2
    )
    # ray 1: sharp branch (atom) through the mirror
    p_in = (x0, y0 + 3.15)
    p_m = (x0 + 1.5, y0 + 3.2)
    p_out = (x0 + 2.25, y0 + s)
    ax.plot([0.5, p_in[0]], [p_in[1] + 0.0, p_in[1]], color=BLUE, lw=2)
    ax.plot([p_in[0], p_m[0]], [p_in[1], p_m[1]], color=BLUE, lw=2, ls=(0, (3, 2)))
    arrow(ax, p_m, p_out, BLUE, lw=2, ls="--")
    arrow(ax, p_out, (p_out[0] + 0.25, 6.45), BLUE, lw=2)
    ax.text(
        0.3,
        p_in[1] + 0.18,
        "in-ray (point, direction,\nweight, label)",
        fontsize=8.5,
        color=BLUE,
        va="bottom",
    )
    ax.text(
        p_out[0] + 0.32,
        6.15,
        "atom: out-ray, weight t\n(sharp branch, label kept)",
        fontsize=8.5,
        color=BLUE,
        va="center",
    )
    # ray 2: reaches a smoothing event -> handle
    q_in = (x0, y0 + 1.7)
    q_h = (x0 + 2.95, y0 + 1.45)
    ax.plot([0.5, q_in[0]], [q_in[1] + 0.35, q_in[1]], color=ORANGE, lw=2)
    arrow(ax, q_in, q_h, ORANGE, lw=2, ls="--")
    ax.add_patch(mp.Circle(q_h, 0.09, color=ORANGE))
    ax.text(0.3, q_in[1] + 0.5, "camera ray", fontsize=8.5, color=ORANGE)
    ax.text(
        q_h[0] - 1.6,
        q_h[1] + 0.32,
        "smoothing event:\nopaque handle h",
        fontsize=8.5,
        color=ORANGE,
    )
    # the global algorithm column
    gx = 7.55
    ax.add_patch(
        mp.FancyBboxPatch(
            (gx, 0.45),
            4.55,
            5.85,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            fc="#f3f2ee",
            ec=MUTED,
        )
    )
    ax.text(gx + 2.27, 6.0, "global algorithm", ha="center", fontsize=11, weight="bold")
    lines = [
        ("knows: cell boxes, faces, neighbours,", INK2),
        ("the camera, which cells emit", INK2),
        ("", INK2),
        ("carries rays between boundaries", INK),
        ("(hand-over = identity) with weight", INK),
        ("and the path's label (smoothed yet?)", INK),
        ("", INK),
        ("asks a cell:", INK),
        ("  trace(ray)  -> atoms | handle | emission", BLUE),
        ("  sample(h)   -> one continuation", ORANGE),
        ("  connect(h, q) -> ray toward lamp sample q", ORANGE),
        ("  read(h)     -> smoothed radiance", ORANGE),
        ("  transmit(ray) -> straight branch only", BLUE),
        ("  apply(u), deposit(ray) on bins", AQUA),
        ("", INK),
        ("solves u = F H u + b on the bins", AQUA),
        ("(smoothed light only)", AQUA),
        ("", INK),
        ("never sees: surfaces, normals,", MUTED),
        ("materials, the cell's events", MUTED),
    ]
    for i, (t, c) in enumerate(lines):
        ax.text(
            gx + 0.15,
            5.6 - i * 0.255,
            t,
            fontsize=8.6,
            color=c,
            family="DejaVu Sans Mono" if t.startswith("  ") else "DejaVu Sans",
        )
    arrow(
        ax,
        (q_h[0] + 0.1, q_h[1] + 0.05),
        (gx - 0.05, 2.6),
        ORANGE,
        lw=1.2,
        style="<|-|>",
        ls=":",
    )
    ax.text(x0 + s + 0.06, 2.42, "h", fontsize=9, color=ORANGE)
    # field form label
    ax.text(
        x0 + s / 2,
        y0 - 0.42,
        "field form on the face bins: smoothed light u only (F_c = P_h M_c P_h, a cache of the same operator)",
        ha="center",
        fontsize=9,
        color=AQUA,
    )
    fig.savefig(OUT / "contract.png", bbox_inches="tight", facecolor=SURF)


contract()
