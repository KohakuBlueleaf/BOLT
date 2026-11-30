"""out/field.png: K4's field mode end to end (records of check_field.py, check_field_noise.py, check_field_mixed.py).
Run:  python figs_field.py"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bolt import toy_room  # noqa: E402
import study  # noqa: E402
from study import OUT, REC  # noqa: E402

INK, INK2, MUTED, SURF = "#22221f", "#5b5a52", "#8a897f", "#fcfcfb"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#c8433a"
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": MUTED,
        "text.color": INK,
    }
)
cam = toy_room.CAMERA
W, H = cam["w"], cam["h"]
LEVELS = ["P4_D16", "P16_D64", "P64_D256"]
NAMES = {"P4_D16": "4 x 16", "P16_D64": "16 x 64", "P64_D256": "64 x 256"}


def tone(img):
    x = img.reshape(H, W, 3).numpy()
    x = x / (1 + x)
    return np.clip(x ** (1 / 2.2), 0, 1)


R = study.pooled_ref()
J = {t: json.load(open(REC / f"check_field_{t}.json")) for t in LEVELS}
Pt = {t: torch.load(REC / f"check_field_{t}.pt") for t in LEVELS}
N = {t: json.load(open(REC / f"check_field_noise_{t}.json")) for t in LEVELS}
Ms = json.load(open(REC / "check_field_mixed_P4_D16_solve.json"))
Mr = json.load(open(REC / "check_field_mixed_P4_D16_render.json"))
Mp = torch.load(REC / "check_field_mixed_P4_D16_render.pt")

fig = plt.figure(figsize=(15.5, 7.4), dpi=150)
fig.patch.set_facecolor(SURF)
gs = fig.add_gridspec(2, 5, hspace=0.45, wspace=0.42)

ax = fig.add_subplot(gs[0, 0])
ax.imshow(tone(R["img"].cpu()), interpolation="nearest")
ax.set_title(f"reference ({R['spp']} spp)", fontsize=9)
ax.axis("off")
ax = fig.add_subplot(gs[0, 1])
ax.imshow(tone(Pt["P16_D64"]["field"]["img"].cpu()), interpolation="nearest")
ax.set_title("field mode, 16 x 64 (8192 spp)", fontsize=9)
ax.axis("off")
vm = 2.0
for i, t in enumerate(LEVELS):
    ax = fig.add_subplot(gs[0, 2 + i])
    m = Pt[t]["map_c23"].numpy() * 100
    im = ax.imshow(m, cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
    c = J[t]["cross"]["c23"]
    ax.set_title(
        f"classes >= 2 error, {NAMES[t]}\n(map: bias + noise)\nbias rms {c['bias_rms']*100:.2f} %, corr. {c['corr_len_px']:.1f} px",
        fontsize=8,
    )
    ax.axis("off")
cb = fig.colorbar(im, ax=fig.axes[-3:], fraction=0.02, pad=0.01)
cb.set_label("% of the mean pixel", fontsize=8)

# autocorrelation of the bias part
ax = fig.add_subplot(gs[1, 0])
for t, col in zip(LEVELS, (ORANGE, BLUE, AQUA)):
    C = J[t]["cross"]["c23"]["C"]
    r = [0] + [int(k) for k in C]
    ax.plot(r, [1] + list(C.values()), "-o", ms=3, color=col, label=NAMES[t])
C = J["P4_D16"]["control_traced"]["c23"]["C"]
ax.plot(
    [int(k) for k in C], list(C.values()), ":", color=MUTED, label="traced (control)"
)
ax.axhline(np.exp(-1), color=MUTED, lw=0.8, ls="--")
ax.set_xlabel("offset r (pixels)")
ax.set_title(
    "autocorrelation of the bias part\n(classes >= 2, cross-correlation)", fontsize=8.5
)
ax.legend(fontsize=7, frameon=False)
ax.set_ylim(-0.6, 1.05)

# per-class offsets against the reference
ax = fig.add_subplot(gs[1, 1])
x = np.arange(4)
for i, (t, col) in enumerate(zip(LEVELS, (ORANGE, BLUE, AQUA))):
    pc = J[t]["per_class"]
    ax.errorbar(
        x + (i - 1) * 0.18,
        [c["rel"] * 100 for c in pc],
        yerr=[c["rel_se"] * 100 for c in pc],
        fmt="o",
        ms=4,
        color=col,
        label=NAMES[t],
        capsize=2,
    )
    pt_ = json.load(open(REC / f"check_field_{t}_thin.json"))["per_class"]
    ax.errorbar(
        x[2:] + (i - 1) * 0.18 + 0.06,
        [c["rel"] * 100 for c in pt_[2:]],
        yerr=[c["rel_se"] * 100 for c in pt_[2:]],
        fmt="o",
        ms=4,
        mfc="white",
        color=col,
        capsize=2,
        label=f"{NAMES[t]}, 1 um gap" if i == 0 else None,
    )
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(x, ["0", "1", "2", ">= 3"])
ax.set_xlabel("class (smoothing events)")
ax.set_ylabel("field - reference (% of the class)")
ax.set_title(
    "per class; hollow: walls 1 um (not 1 mm)\ninside the faces (own reference)",
    fontsize=8.5,
)
ax.legend(fontsize=7, frameon=False)

# the field's own Monte Carlo against its representation error
ax = fig.add_subplot(gs[1, 2])
bias = [J[t]["cross"]["c23"]["bias_rms"] * 100 for t in LEVELS]
dep = [N[t]["second_deposit"]["c23"]["rms"] * 100 / np.sqrt(2) for t in LEVELS]
bld = [N[t]["second_build"]["c23"]["rms"] * 100 / np.sqrt(2) for t in LEVELS]
xx = np.arange(3)
ax.bar(xx - 0.25, bias, 0.25, color=BLUE, label="bias part (cross-corr.)")
ax.bar(xx, dep, 0.25, color=ORANGE, label="from the deposit (2^21 particles)")
ax.bar(xx + 0.25, bld, 0.25, color=AQUA, label="from the build's walks")
ax.set_xticks(xx, [NAMES[t] for t in LEVELS])
ax.set_ylabel("rms, % of the mean pixel")
ax.set_title(
    "what the error is made of\n(classes >= 2; field parts at 1024 spp, matched)",
    fontsize=8.5,
)
ax.legend(fontsize=7, frameon=False)

# mixed: matched (a) - (c)
ax = fig.add_subplot(gs[1, 3])
m = Mp["matched"]
d = (
    (m["a"]["cls"][:, 2:, 1].sum(1) - m["c"]["cls"][:, 2:, 1].sum(1))
    / R["img"][:, 1].mean()
).reshape(H, W).cpu().numpy() * 100
im = ax.imshow(d, cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
ma = Mr["matched_a_minus_c"]
dd = (m["a"]["cls"] - m["c"]["cls"]).abs().sum((1, 2))
vv = m["c"]["cls"].abs().sum((1, 2))
same = int((dd <= 1e-14 * vv).sum())
ax.set_title(
    f"(a) - (c), classes >= 2, matched\ncell {Ms['T']} traced; {same} of {ma['pixels']}\npixels unchanged to 1e-14",
    fontsize=8,
)
ax.axis("off")
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

# mixed: per class (a), (b), (c)
ax = fig.add_subplot(gs[1, 4])
pc_c = J["P4_D16"]["per_class"]
pc_a = Mr["a_per_class"]
pc_b = json.load(open(REC / "check_i_pool.json"))
vals = {
    "(c) all field": [(c["rel"], c["rel_se"]) for c in pc_c],
    "(a) one traced": [(c["rel"], c["rel_se"]) for c in pc_a],
    "(b) all traced": [
        (pc_b[f"class{k}"]["rel"], pc_b[f"class{k}"]["rel_se"]) for k in range(4)
    ],
}
for i, ((nm, v), col) in enumerate(zip(vals.items(), (BLUE, ORANGE, INK2))):
    ax.errorbar(
        x + (i - 1) * 0.18,
        [a * 100 for a, _ in v],
        yerr=[s * 100 for _, s in v],
        fmt="o",
        ms=4,
        color=col,
        label=nm,
        capsize=2,
    )
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xticks(x, ["0", "1", "2", ">= 3"])
ax.set_title("mixed, 4 x 16: against the reference\n(% of the class)", fontsize=8.5)
ax.legend(fontsize=7, frameon=False)
fig.savefig(OUT / "field.png", facecolor=SURF, bbox_inches="tight")
print(OUT / "field.png")
