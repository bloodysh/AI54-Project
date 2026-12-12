"""Additional analyses: caption/label checks, fixed-prompt study across checkpoints,
and a nearest-neighbour memorisation check against the training set."""

import argparse
import json
import os

import torch
from datasets import load_dataset
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from common import CAPTION_TEMPLATES, CLASS_NAMES, DATASET, EVAL_PROMPT, get_device, load_pipeline

CLIP_MODEL = "openai/clip-vit-large-patch14"
OUT = "outputs/analysis"

FIXED_PROMPTS = [
    ("familiar", "a photo of pizza"),
    ("familiar", "a photo of steak"),
    ("familiar", "a photo of sushi"),
    ("novel scene", "a photo of sushi on a wooden table at the beach"),
    ("unseen class", "a photo of a burger"),
]
CHECKPOINTS = [500, 1000, 1500]
SEEDS = [7, 8]


def load_clip():
    device = get_device()
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()
    return model, CLIPProcessor.from_pretrained(CLIP_MODEL), device


@torch.no_grad()
def image_embeddings(model, processor, device, images):
    embs = []
    for i in range(0, len(images), 16):
        inputs = processor(images=images[i:i + 16], return_tensors="pt").to(device)
        vision = model.vision_model(pixel_values=inputs["pixel_values"])
        emb = model.visual_projection(vision.pooler_output)
        embs.append(emb / emb.norm(dim=-1, keepdim=True))
    return torch.cat(embs).cpu()


@torch.no_grad()
def text_embeddings(model, processor, device, texts):
    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
    out = model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    emb = model.text_projection(out.pooler_output)
    return (emb / emb.norm(dim=-1, keepdim=True)).cpu()


def caption_check(clip):
    """Zero-shot CLIP check of every training label; flagged images are saved for manual inspection."""
    model, processor, device = clip
    ds = load_dataset(DATASET, split="train")
    images = [ex["image"].convert("RGB") for ex in ds]
    labels = ds["label"]
    img = image_embeddings(model, processor, device, images)
    txt = text_embeddings(model, processor, device, [EVAL_PROMPT.format(c) for c in CLASS_NAMES])
    probs = (100 * img @ txt.T).softmax(dim=1)
    pred = probs.argmax(dim=1).tolist()

    out_dir = os.path.join(OUT, "caption_check")
    os.makedirs(out_dir, exist_ok=True)
    flagged = []
    for i, (p, l) in enumerate(zip(pred, labels)):
        if p != l:
            name = f"train{i:03d}_label-{CLASS_NAMES[l]}_clip-{CLASS_NAMES[p]}.jpg"
            images[i].save(os.path.join(out_dir, name), quality=90)
            flagged.append({"index": i, "label": CLASS_NAMES[l], "clip_prediction": CLASS_NAMES[p],
                            "clip_prob_label": round(probs[i, l].item(), 3), "file": name})
    result = {"n_images": len(images), "n_agree": len(images) - len(flagged),
              "caption_templates": CAPTION_TEMPLATES, "flagged": flagged}
    with open(os.path.join(out_dir, "caption_check.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"[captions] CLIP agrees with {result['n_agree']}/{len(images)} labels; "
          f"{len(flagged)} flagged -> {out_dir}")
    return img, labels, images


def fixed_prompts():
    """Same prompts and seeds for the base model and every saved checkpoint."""
    out_dir = os.path.join(OUT, "fixed_prompts")
    os.makedirs(out_dir, exist_ok=True)
    pipe = load_pipeline()
    for step in CHECKPOINTS:
        pipe.load_lora_weights(f"outputs/lora/checkpoint-{step}", adapter_name=f"step{step}")

    manifest = []
    variants = [("base", None)] + [(f"step{s}", f"step{s}") for s in CHECKPOINTS]
    for variant, adapter in variants:
        if adapter is None:
            pipe.disable_lora()
        else:
            pipe.enable_lora()
            pipe.set_adapters([adapter], adapter_weights=[1.0])
        for p_idx, (kind, prompt) in enumerate(FIXED_PROMPTS):
            for seed in SEEDS:
                path = os.path.join(out_dir, f"p{p_idx}_{variant}_seed{seed}.png")
                if not os.path.exists(path):
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    pipe(prompt, num_inference_steps=30, guidance_scale=7.5, generator=gen).images[0].save(path)
                manifest.append({"prompt": prompt, "kind": kind, "variant": variant, "seed": seed,
                                 "steps": 30, "guidance": 7.5, "sampler": "DPM-Solver++", "file": path})
        print(f"[fixed prompts] {variant} done")
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def memorisation(clip, train_emb, train_labels, train_images):
    """Cosine similarity of each image to its nearest training image (CLIP ViT-L/14 space)."""
    model, processor, device = clip
    test = load_dataset(DATASET, split="test")
    sets = {"real test": [ex["image"].convert("RGB") for ex in test]}
    for variant in ("base", "lora"):
        sets[f"generated ({variant})"] = [
            Image.open(os.path.join("outputs/eval", variant, c, f)).convert("RGB")
            for c in CLASS_NAMES for f in sorted(os.listdir(os.path.join("outputs/eval", variant, c)))
            if f.endswith(".png")
        ]

    out_dir = os.path.join(OUT, "memorisation")
    os.makedirs(out_dir, exist_ok=True)
    summary, top_pairs = {}, []
    for name, imgs in sets.items():
        sims = image_embeddings(model, processor, device, imgs) @ train_emb.T
        best, idx = sims.max(dim=1)
        summary[name] = {
            "n": len(imgs),
            "nn_similarity_mean": best.mean().item(),
            "nn_similarity_median": best.median().item(),
            "nn_similarity_max": best.max().item(),
            "share_above_0.95": (best > 0.95).float().mean().item(),
            "share_above_0.90": (best > 0.90).float().mean().item(),
        }
        torch.save(best, os.path.join(out_dir, f"nn_{name.split()[0]}_{name.split('(')[-1].strip(')')}.pt"))
        if name == "generated (lora)":
            order = best.argsort(descending=True)[:4].tolist()
            for rank, i in enumerate(order):
                imgs[i].save(os.path.join(out_dir, f"top{rank}_generated.jpg"), quality=90)
                train_images[idx[i]].save(os.path.join(out_dir, f"top{rank}_train.jpg"), quality=90)
                top_pairs.append({"rank": rank, "similarity": best[i].item(), "train_index": idx[i].item()})
    summary["top_lora_pairs"] = top_pairs
    with open(os.path.join(out_dir, "memorisation.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for name, s in summary.items():
        if name != "top_lora_pairs":
            print(f"[memorisation] {name}: mean {s['nn_similarity_mean']:.3f}, max {s['nn_similarity_max']:.3f}, "
                  f">0.95: {100 * s['share_above_0.95']:.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("parts", nargs="*", default=["captions", "memorisation", "prompts"])
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if {"captions", "memorisation"} & set(args.parts):
        clip = load_clip()
        train_emb, train_labels, train_images = caption_check(clip)
        if "memorisation" in args.parts:
            memorisation(clip, train_emb, train_labels, train_images)
        del clip
    if "prompts" in args.parts:
        fixed_prompts()


if __name__ == "__main__":
    main()
