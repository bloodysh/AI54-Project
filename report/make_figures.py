"""Builds the figures used in report.typ from the training/evaluation outputs."""

import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import CAPTION_TEMPLATES, CLASS_NAMES, DATASET  # noqa: E402

OUT = os.path.join(ROOT, "report", "figures")
LORA = os.path.join(ROOT, "outputs", "lora")
GEN = os.path.join(ROOT, "outputs", "generated")
EVAL = os.path.join(ROOT, "outputs", "eval", "metrics.json")

plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "dejavuserif"})


def square(img, size):
    img = img.convert("RGB")
    s = min(img.size)
    left, top = (img.width - s) // 2, (img.height - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


def image_grid(rows, size, gap=6, col_gap_after=None, big_gap=24):
    n_cols = len(rows[0])
    extra = big_gap - gap if col_gap_after is not None else 0
    w = n_cols * size + (n_cols - 1) * gap + extra
    h = len(rows) * size + (len(rows) - 1) * gap
    grid = Image.new("RGB", (w, h), "white")
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            x = c * (size + gap) + (extra if col_gap_after is not None and c > col_gap_after else 0)
            grid.paste(square(img, size), (x, r * (size + gap)))
    return grid


def fig_dataset():
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train")
    picks = {n: [] for n in CLASS_NAMES}
    for ex in ds:
        name = CLASS_NAMES[ex["label"]]
        if len(picks[name]) < 2:
            picks[name].append(ex["image"])
        if all(len(v) == 2 for v in picks.values()):
            break
    row = [img for n in CLASS_NAMES for img in picks[n]]
    image_grid([row], 256).save(os.path.join(OUT, "dataset.jpg"), quality=88)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.set_xlim(-1, 110)
    ax.set_ylim(0, 40)
    ax.axis("off")

    frozen, trained, data = "#dfe6ee", "#f6c89f", "#ffffff"

    def box(x, y, w, h, text, color, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=color, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, text=None, dy=1.2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     lw=0.8, color="#333333"))
        if text:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=7)

    box(0, 29, 15, 7, "Caption\n\"a photo of\nsushi\"", data)
    box(21, 29, 18, 7, "CLIP text encoder\n(frozen)", frozen)
    arrow(15.8, 32.5, 20.6, 32.5)

    box(0, 13, 15, 7, "Image\n512×512×3", data)
    box(21, 13, 18, 7, "VAE encoder\n(frozen)", frozen)
    arrow(15.8, 16.5, 20.6, 16.5)
    box(45, 13, 12, 7, "add noise ε\n(step t)", data)
    arrow(39.8, 16.5, 44.6, 16.5, "$z_0$")
    ax.text(30, 11.2, "latent 64×64×4", ha="center", va="top", fontsize=6.5, style="italic")

    box(64, 9, 20, 27, "", frozen)
    ax.text(74, 32.5, "U-Net (frozen)", ha="center", va="center", fontsize=8, fontweight="bold")
    for i, label in enumerate(["self-attn + LoRA", "cross-attn + LoRA", "ResNet blocks"]):
        color = trained if "LoRA" in label else "#f2f2f2"
        ax.add_patch(FancyBboxPatch((65.5, 25 - i * 6.5), 17, 4.2, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc=color, ec="#555555", lw=0.6))
        ax.text(74, 27.1 - i * 6.5, label, ha="center", va="center", fontsize=6.3)

    arrow(39.8, 32.5, 63.6, 32.5, "text embeddings 77×768")
    arrow(57.8, 16.5, 63.6, 16.5, "$z_t$, t")

    box(91, 18, 16, 8, "MSE loss\n$\\|\\varepsilon - \\hat{\\varepsilon}\\|^2$", data)
    arrow(84.8, 22, 90.6, 22, "$\\hat{\\varepsilon}$")

    ax.add_patch(FancyBboxPatch((45, 0.3), 50, 7, boxstyle="round,pad=0.3,rounding_size=1",
                                fc="#fbfbfb", ec="#999999", lw=0.6, ls="--"))
    ax.text(70, 3.8,
            "LoRA on attention projections q, k, v, out\n"
            "$W' = W_0 + (\\alpha/r)\\,BA$,  $B\\in\\mathbb{R}^{d\\times r}$, $A\\in\\mathbb{R}^{r\\times k}$, r = 8",
            ha="center", va="center", fontsize=6.8, linespacing=1.5)

    ax.add_patch(FancyBboxPatch((0.5, 5.2), 3, 2.3, boxstyle="round,pad=0.2", fc=frozen, ec="#333333", lw=0.6))
    ax.text(5, 6.35, "frozen", va="center", fontsize=7)
    ax.add_patch(FancyBboxPatch((0.5, 1.2), 3, 2.3, boxstyle="round,pad=0.2", fc=trained, ec="#333333", lw=0.6))
    ax.text(5, 2.35, "trained (LoRA)", va="center", fontsize=7)

    fig.savefig(os.path.join(OUT, "architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_loss():
    steps, losses, lrs = [], [], []
    with open(os.path.join(LORA, "loss_log.csv")) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            losses.append(float(row["loss"]))
            lrs.append(float(row["lr"]))
    w = 50
    smooth = [sum(losses[max(0, i - w + 1):i + 1]) / len(losses[max(0, i - w + 1):i + 1])
              for i in range(len(losses))]

    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.plot(steps, losses, color="#9ab7d3", lw=0.5, alpha=0.6, label="per-step loss")
    ax.plot(steps, smooth, color="#c0392b", lw=1.3, label=f"moving average ({w})")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("noise-prediction MSE")
    ax.set_ylim(0, 0.65)
    ax2 = ax.twinx()
    ax2.plot(steps, lrs, color="#555555", lw=0.9, ls="--", label="learning rate")
    ax2.set_ylabel("learning rate")
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "loss.png"), dpi=300)
    plt.close(fig)


def fig_progression():
    steps = [0, 250, 500, 1000, 1500]
    rows = [[Image.open(os.path.join(LORA, "samples", f"step{s:05d}_{n}.png")) for s in steps]
            for n in CLASS_NAMES]
    image_grid(rows, 256).save(os.path.join(OUT, "progression.jpg"), quality=88)


def fig_compare():
    rows = []
    for n in CLASS_NAMES:
        base = [Image.open(os.path.join(GEN, f"a_photo_of_{n}_base_{i}.png")) for i in range(2)]
        lora = [Image.open(os.path.join(GEN, f"a_photo_of_{n}_lora_{i}.png")) for i in range(2)]
        rows.append(base + lora)
    image_grid(rows, 256, col_gap_after=1).save(os.path.join(OUT, "compare.jpg"), quality=88)


def fig_kid():
    with open(EVAL) as f:
        m = json.load(f)
    series = [("real train (ref.)", "real_train (reference)", "#7f8c8d"),
              ("base SD 1.5", "base", "#5d8aa8"),
              ("SD 1.5 + LoRA", "lora", "#e67e22")]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    width = 0.26
    for i, (label, key, color) in enumerate(series):
        means = [1000 * m[key]["per_class"][c]["KID_mean"] for c in CLASS_NAMES]
        stds = [1000 * m[key]["per_class"][c]["KID_std"] for c in CLASS_NAMES]
        xs = [j + (i - 1) * width for j in range(len(CLASS_NAMES))]
        ax.bar(xs, means, width, yerr=stds, color=color, label=label, capsize=2, error_kw={"lw": 0.7})
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("KID ×10$^{-3}$ (↓ better)")
    ax.axhline(0, color="black", lw=0.5)
    ax.legend(fontsize=6.5, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "kid.png"), dpi=300)
    plt.close(fig)


ANALYSIS = os.path.join(ROOT, "outputs", "analysis")


def fig_captions():
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="train")
    examples = []
    seen = set()
    for i, ex in enumerate(ds):
        if ex["label"] not in seen:
            seen.add(ex["label"])
            name = CLASS_NAMES[ex["label"]]
            caption = CAPTION_TEMPLATES[[0, 1, 4][ex["label"]]].format(name)
            examples.append((ex["image"], f"label: {name}\ne.g. \"{caption}\"", "#1e7b34"))
        if len(seen) == 3:
            break
    with open(os.path.join(ANALYSIS, "caption_check", "caption_check.json")) as f:
        flagged = json.load(f)["flagged"]
    content = {83: "French fries", 122: "cup of tea", 368: "fried dish"}
    for item in flagged:
        img = Image.open(os.path.join(ANALYSIS, "caption_check", item["file"]))
        text = f"label: {item['label']}  (CLIP: {item['clip_prediction']})\nshows: {content.get(item['index'], '?')}"
        examples.append((img, text, "#b03a2e"))

    fig, axes = plt.subplots(1, len(examples), figsize=(7.4, 1.75))
    for ax, (img, text, color) in zip(axes, examples):
        ax.imshow(square(img, 256))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(color)
            s.set_linewidth(1.5)
        ax.set_xlabel(text, fontsize=5.6, color=color, labelpad=2)
    fig.tight_layout(pad=0.2, w_pad=0.4)
    fig.savefig(os.path.join(OUT, "captions.jpg"), dpi=250, pil_kwargs={"quality": 88})
    plt.close(fig)


def fig_fixed_prompts():
    d = os.path.join(ANALYSIS, "fixed_prompts")
    cols = ["pizza", "steak", "sushi", "sushi, beach\n(novel scene)", "burger\n(unseen class)"]
    rows = [("base", "base (step 0)"), ("step500", "step 500"), ("step1000", "step 1000"), ("step1500", "step 1500")]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(7.0, 5.9))
    for r, (variant, row_label) in enumerate(rows):
        for c, col_label in enumerate(cols):
            ax = axes[r][c]
            ax.imshow(square(Image.open(os.path.join(d, f"p{c}_{variant}_seed7.png")), 256))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_label, fontsize=7.5)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=7.5)
    fig.tight_layout(pad=0.2, h_pad=0.25, w_pad=0.25)
    fig.savefig(os.path.join(OUT, "fixed_prompts.jpg"), dpi=220, pil_kwargs={"quality": 88})
    plt.close(fig)


def fig_memorisation():
    import torch

    d = os.path.join(ANALYSIS, "memorisation")
    fig = plt.figure(figsize=(7.2, 1.9))
    gs = fig.add_gridspec(1, 5, width_ratios=[2.2, 1, 1, 1, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    series = [("real test", "nn_real_real test.pt", "#7f8c8d"),
              ("base SD 1.5", "nn_generated_base.pt", "#5d8aa8"),
              ("SD 1.5 + LoRA", "nn_generated_lora.pt", "#e67e22")]
    for label, fname, color in series:
        vals = torch.load(os.path.join(d, fname)).numpy()
        ax.hist(vals, bins=24, range=(0.75, 1.0), histtype="step", lw=1.3, color=color, label=label, density=True)
    ax.set_xlabel("cosine similarity to nearest training image", fontsize=7)
    ax.set_ylabel("density", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6, loc="upper left", framealpha=0.9)

    with open(os.path.join(d, "memorisation.json")) as f:
        pairs = json.load(f)["top_lora_pairs"]
    for k, rank in enumerate([0, 2]):
        for j, (kind, title) in enumerate([("generated", "generated"), ("train", "nearest train")]):
            a = fig.add_subplot(gs[1 + 2 * k + j])
            a.imshow(square(Image.open(os.path.join(d, f"top{rank}_{kind}.jpg")), 256))
            a.set_xticks([])
            a.set_yticks([])
            a.set_title(f"{title}" + (f"\ncos = {pairs[rank]['similarity']:.3f}" if j == 0 else "\n"), fontsize=6.5)
    fig.savefig(os.path.join(OUT, "memorisation.jpg"), dpi=250, bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    targets = sys.argv[1:]
    for fn in (fig_dataset, fig_architecture, fig_loss, fig_progression, fig_compare, fig_kid,
               fig_captions, fig_fixed_prompts, fig_memorisation):
        if targets and fn.__name__ not in targets:
            continue
        fn()
        print(f"built {fn.__name__}")
