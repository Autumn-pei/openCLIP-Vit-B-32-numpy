import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from clip import CLIP

root = Path(__file__).resolve().parent
figs = root / "Experiment_Report_Template_SZU_Python2026" / "figs"
figs.mkdir(parents=True, exist_ok=True)

model = CLIP()
demo = json.loads((root / "demo_data/cases.json").read_text(encoding="utf-8"))
gallery = demo["gallery"]
paths = [root / "demo_data" / row["image"] for row in gallery]

images = np.concatenate([model.encode_image(p) for p in paths])
texts = model.encode_text([row["text"] for row in gallery])
S = model.similarity(images, texts)

plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8})

fig, ax = plt.subplots(figsize=(6.2, 5.2))
im = ax.imshow(S, cmap="RdYlBu_r", vmin=0.40, vmax=0.85)
for i in range(S.shape[0]):
    for j in range(S.shape[1]):
        ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=7.2,
                color="white" if S[i, j] > 0.74 or S[i, j] < 0.48 else "black")
for i in range(S.shape[0]):
    ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="black", lw=1.4))
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels([f"T{i+1}" for i in range(10)])
ax.set_yticklabels([f"I{i+1}" for i in range(10)])
ax.set_xlabel("text index (caption + headline)")
ax.set_ylabel("image index")
ax.set_title("Cosine similarity, 10 images $\\times$ 10 texts\n"
             f"diagonal mean {np.diagonal(S).mean():.3f} vs off-diagonal {S[~np.eye(10, dtype=bool)].mean():.3f}",
             fontsize=9.5)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("cosine")
fig.tight_layout()
fig.savefig(figs / "fig_sim.png", dpi=300)
plt.close(fig)

import textwrap
t2i = [c for c in demo["cases"] if c["direction"] == "text_to_image"]
fig, axes = plt.subplots(2, 5, figsize=(10.0, 4.6),
                         gridspec_kw={"height_ratios": [2.6, 1.2]})
for col, case in enumerate(t2i):
    scores = S[:, case["query_index"]]
    best = int(np.argsort(-scores)[0])
    img = Image.open(paths[best]).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    top = axes[0, col]
    top.imshow(img)
    top.set_xticks([]); top.set_yticks([])
    top.set_title(f"{case['case_id']}   cos = {scores[best]:.3f}", fontsize=8.8, pad=5)

    box = axes[1, col]
    box.set_xlim(0, 1); box.set_ylim(0, 1)
    box.set_xticks([]); box.set_yticks([])
    for spine in box.spines.values():
        spine.set_visible(False)
    query = " ".join(gallery[case["query_index"]]["text"].split())
    wrapped = textwrap.fill(query[:95] + (" ..." if len(query) > 95 else ""), 30)
    box.text(0.0, 0.98, wrapped, ha="left", va="top", fontsize=6.5, linespacing=1.4)
fig.suptitle("Text-to-image retrieval: the top-1 image returned for five held-out queries",
             fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(figs / "fig_cases.png", dpi=300, bbox_inches="tight")
plt.close(fig)

names = ["max-shift removed\nin softmax", "patchify by\ndirect reshape",
         "residual on the\nnormalized value", "final L2 norm\nremoved"]
diffs = [4.31e-07, 2.993e-01, 4.517e-01, 2.020e+00]
accs = [1.00, 0.30, 0.10, 1.00]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
colors = ["#4c72b0" if d < 1e-3 else "#c44e52" for d in diffs]
bars = ax.barh(names, diffs, color=colors, height=0.55)
ax.set_xscale("log")
ax.set_xlim(1e-7, 2e3)
ax.axvline(4.31e-07, color="black", ls="--", lw=0.9, label="correct implementation")
ax.set_xlabel("max |difference| against the FP32 reference (log scale)", fontsize=8.5)
ax.tick_params(labelsize=8)
for bar, d, a in zip(bars, diffs, accs):
    ax.text(d * 1.6, bar.get_y() + bar.get_height() / 2,
            f"{d:.2e}   (diag top-1 {a:.2f})", va="center", fontsize=7.4)
ax.set_ylim(3.7, -0.7)
ax.legend(loc="lower right", fontsize=7.4, frameon=False)
ax.set_title("Effect of four single-line mistakes on the image embedding", fontsize=9.5)
fig.tight_layout()
fig.savefig(figs / "fig_ablation.png", dpi=300)
plt.close(fig)

print("saved:", [p.name for p in figs.iterdir()])
