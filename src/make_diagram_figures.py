"""
Thesis diagrams (Chapters 1-3), redrawn after the pre-defense corrections
=========================================================================
  figures/figure_1_1_flood_stats.png      population exposed to flood risk (Rentschler, Salhab & Jafino, 2022)
  figures/figure_1_2_system_pipeline.png  where DRISHTI-Bn sits in a disaster-information workflow
  figures/figure_2_1_lora.png             LoRA update on a frozen weight matrix
  figures/figure_3_1_architecture.png     CLS-Only model (solid) + multi-task caption branch (dashed)
  figures/figure_3_3_xai_pipeline.png     explanation and reliability analysis

The old versions (BanglaBERT drawn as the caption decoder, satellite input, ECE 2.16%,
"fused" XAI output, figure numbers baked into the image) are in figures_superseded/.
No figure number or caption is drawn inside the image: captions go below the figure in Word.
Usage: python src/make_diagram_figures.py
"""
import os
import matplotlib, matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = lambda f: os.path.join(ROOT, "figures", f)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

C = dict(blue="#1E5AA8", blue_l="#E8F1FA", grey="#4B5563", grey_l="#F3F4F6",
         ink="#111827", body="#1F2937")


def box(ax, x, y, w, h, title, body="", fc="grey_l", ec="grey", dashed=False, tsize=10.5, bsize=8.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=C[fc], ec=C[ec], lw=1.6, ls="--" if dashed else "-"))
    if body:
        nlines = body.count("\n") + 1
        pad = 0.055 if (nlines == 1 and h >= 0.25) else (0.045 if nlines == 1 and h >= 0.2 else 0.035)
        if h >= 0.4 and nlines <= 3:
            pad = 0.08
        ty = y + h - pad
        ax.text(x + w / 2, ty, title, ha="center", va="top",
                fontsize=tsize, fontweight="bold", color=C["ink"])
        ax.text(x + w / 2, ty - 0.048, body, ha="center", va="top", fontsize=bsize,
                color=C["body"], linespacing=1.45)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color=C["ink"])


def arrow(ax, p, q, color="grey", dashed=False, text=None, toff=(0, 0.012)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.4,
                                 color=C[color], ls="--" if dashed else "-"))
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha="center",
                va="bottom", fontsize=8.0, color=C[color], style="italic")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT(name), dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("[+] figures/" + name)


# ---- Figure 1.1: flood exposure ---------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 2.6))
exp, rest = 94.424, 164.109 - 94.424
ax.barh([0], [exp], color=C["blue"], height=0.5)
ax.barh([0], [rest], left=[exp], color="#CBD5E0", height=0.5)
ax.text(exp / 2, 0, f"Exposed to flood risk\n{exp:.2f} million (57.5%)", ha="center", va="center",
        color="white", fontweight="bold", fontsize=10)
ax.text(exp + rest / 2, 0, f"Not exposed\n{rest:.2f} million (42.5%)", ha="center", va="center",
        color=C["ink"], fontsize=10)
ax.set_xlim(0, 164.109); ax.set_yticks([]); ax.set_xlabel("Population of Bangladesh (millions; total 164.1; > 0.15 m inundation, 1-in-100-year flood)")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
save(fig, "figure_1_1_flood_stats.png")

# ---- Figure 1.2: workflow and scope -------------------------------------------------
fig, ax = canvas(11, 5.2)
box(ax, 0.01, 0.56, 0.2, 0.36, "Social-media posts", "disaster photograph\n+ accompanying text\n(Bengali)",
    "grey_l", "grey")
box(ax, 0.26, 0.56, 0.2, 0.36, "Preprocessing", "resize 224 × 224, normalize\nBanglaBERT tokenization\n(max 128 tokens)",
    "grey_l", "grey")
ax.add_patch(FancyBboxPatch((0.495, 0.08), 0.255, 0.9, boxstyle="round,pad=0.01,rounding_size=0.02",
                            fc="none", ec=C["blue"], lw=2.2))
ax.text(0.6225, 0.955, "Scope of this thesis", ha="center", va="top", fontsize=9, color=C["blue"],
        fontweight="bold")
box(ax, 0.51, 0.56, 0.225, 0.33, "DRISHTI-Bn", "ViT-Base/16 + BanglaBERT\nLoRA (r = 8) adapters\nclassification head",
    "blue_l", "blue")
box(ax, 0.51, 0.12, 0.225, 0.33, "Analysis outputs", "Grad-CAM heat map\ncalibrated confidence\nBengali text (experimental)",
    "blue_l", "blue")
box(ax, 0.79, 0.56, 0.2, 0.36, "Damage category", "Severe Damage\nHumanitarian Rescue\nAffected People",
    "blue_l", "blue")
box(ax, 0.79, 0.12, 0.2, 0.33, "Responder use", "triage dashboard,\nalerts, resource planning\n(not implemented)",
    "grey_l", "grey", dashed=True)
arrow(ax, (0.21, 0.74), (0.26, 0.74), "grey"); arrow(ax, (0.46, 0.74), (0.51, 0.74), "grey")
arrow(ax, (0.735, 0.74), (0.79, 0.74), "blue"); arrow(ax, (0.6225, 0.56), (0.6225, 0.45), "blue")
arrow(ax, (0.89, 0.56), (0.89, 0.45), "grey", dashed=True)
arrow(ax, (0.735, 0.285), (0.79, 0.285), "grey", dashed=True)
save(fig, "figure_1_2_system_pipeline.png")

# ---- Figure 2.1: LoRA -----------------------------------------------------------------
fig, ax = canvas(9, 3.6)
box(ax, 0.02, 0.38, 0.13, 0.24, "Input x", "x ∈ ℝ^d", "grey_l", "grey")
box(ax, 0.27, 0.6, 0.27, 0.3, "Pre-trained W₀ (frozen)", "W₀ ∈ ℝ^(d × d)\nno gradient", "grey_l", "grey")
box(ax, 0.22, 0.08, 0.16, 0.3, "A (trainable)", "A ∈ ℝ^(r × d)\nrandom init", "blue_l", "blue")
box(ax, 0.44, 0.08, 0.16, 0.3, "B (trainable)", "B ∈ ℝ^(d × r)\ninitialized to 0", "blue_l", "blue")
ax.add_patch(matplotlib.patches.Ellipse((0.72, 0.5), 0.045, 0.11, fc=C["grey_l"], ec=C["grey"], lw=1.6))
ax.text(0.72, 0.5, "+", ha="center", va="center", fontsize=16, color=C["ink"], fontweight="bold")
box(ax, 0.83, 0.38, 0.15, 0.24, "Output h", "h ∈ ℝ^d", "grey_l", "grey")
arrow(ax, (0.15, 0.55), (0.27, 0.72), "grey"); arrow(ax, (0.15, 0.45), (0.22, 0.25), "grey")
arrow(ax, (0.38, 0.23), (0.44, 0.23), "blue")
ax.text(0.41, 0.42, "rank r ≪ d", ha="center", fontsize=8.5, color=C["blue"], style="italic")
arrow(ax, (0.54, 0.75), (0.69, 0.53), "grey"); arrow(ax, (0.6, 0.23), (0.69, 0.47), "blue", text="× α / r", toff=(0.03, -0.01))
arrow(ax, (0.765, 0.5), (0.83, 0.5), "grey")
ax.text(0.5, 0.97, "h = W₀x + (α / r)·BAx      (this study: r = 8, α = 16, on query and value projections)",
        ha="center", va="top", fontsize=10, color=C["ink"])
save(fig, "figure_2_1_lora.png")

# ---- Figure 3.1: architecture ---------------------------------------------------------------
fig, ax = canvas(12, 5.5)
ax.set_ylim(0.13, 1.03)
box(ax, 0.01, 0.62, 0.14, 0.26, "Image", "224 × 224", "grey_l", "grey")
box(ax, 0.01, 0.2, 0.14, 0.26, "Bengali text", "≤ 128 tokens", "grey_l", "grey")
box(ax, 0.2, 0.6, 0.22, 0.3, "ViT-Base/16 encoder", "Frozen + LoRA (q, v)",
    "blue_l", "blue")
box(ax, 0.2, 0.18, 0.22, 0.3, "BanglaBERT encoder", "Frozen + LoRA (q, v)",
    "blue_l", "blue")
box(ax, 0.47, 0.42, 0.17, 0.18, "Concatenate", "[v_CLS ; t_CLS]", "grey_l", "grey", bsize=8.6)
box(ax, 0.68, 0.4, 0.15, 0.22, "MLP head", "1536 → 512 → 3", "blue_l", "blue")
box(ax, 0.87, 0.4, 0.12, 0.22, "Softmax", "Severe Damage\nHumanitarian Rescue\nAffected People", "blue_l", "blue",
    bsize=7.8)
box(ax, 0.47, 0.72, 0.43, 0.22, "Caption decoder (multi-task)",
    "3-layer Transformer\nCross-attention → Bengali",
    "grey_l", "grey", dashed=True, tsize=10.0)
arrow(ax, (0.15, 0.75), (0.2, 0.75), "grey"); arrow(ax, (0.15, 0.33), (0.2, 0.33), "grey")
arrow(ax, (0.42, 0.68), (0.5, 0.6), "blue", text="v_CLS", toff=(0.055, -0.005))
arrow(ax, (0.42, 0.36), (0.5, 0.42), "blue", text="t_CLS", toff=(0.045, -0.03))
arrow(ax, (0.42, 0.84), (0.47, 0.84), "grey", dashed=True)
ax.text(0.442, 0.96, "196\npatches", ha="center", va="bottom", fontsize=7.8, color=C["grey"], style="italic")
arrow(ax, (0.64, 0.51), (0.68, 0.51), "blue"); arrow(ax, (0.83, 0.51), (0.87, 0.51), "blue")
save(fig, "figure_3_1_architecture.png")

# ---- Figure 3.3: explanation and reliability analysis ---------------------------------------
fig, ax = canvas(12, 5.6)
box(ax, 0.01, 0.4, 0.14, 0.22, "Test image", "n = 375", "grey_l", "grey")
box(ax, 0.2, 0.4, 0.15, 0.22, "Trained model", "CLS-Only (main)\nMulti-task v3", "blue_l", "blue")
box(ax, 0.42, 0.74, 0.25, 0.2, "Grad-CAM", "Last ViT block input", "blue_l", "blue")
box(ax, 0.42, 0.5, 0.25, 0.2, "Attention Rollout", "All 12 ViT layers", "blue_l", "blue")
box(ax, 0.42, 0.26, 0.25, 0.2, "Decoder cross-attention", "Caption tokens only", "grey_l", "grey",
    dashed=True)
box(ax, 0.42, 0.02, 0.25, 0.2, "Temperature scaling", "Fitted on val (n = 373)", "blue_l", "blue")
box(ax, 0.73, 0.5, 0.26, 0.44, "Faithfulness test", "Patch deletion (10–50%)\nProbability drop\nTop-10% IoU",
    "blue_l", "blue")
box(ax, 0.73, 0.02, 0.26, 0.3, "Calibration metrics", "ECE, NLL, Brier\nReliability diagram", "grey_l", "grey")
arrow(ax, (0.15, 0.51), (0.2, 0.51), "grey")
for y in (0.84, 0.6, 0.36, 0.12):
    arrow(ax, (0.35, 0.51), (0.42, y), "grey" if y == 0.36 else "blue",
          dashed=y == 0.36)
arrow(ax, (0.67, 0.84), (0.73, 0.78), "blue"); arrow(ax, (0.67, 0.6), (0.73, 0.66), "blue")
arrow(ax, (0.67, 0.36), (0.73, 0.55), "grey", dashed=True); arrow(ax, (0.67, 0.12), (0.73, 0.17), "blue")
save(fig, "figure_3_3_xai_pipeline.png")
