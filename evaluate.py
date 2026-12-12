"""Quantitative evaluation: FID / KID against the held-out test split, CLIP score and
CLIP zero-shot class accuracy, for the base model vs the LoRA fine-tuned model."""

import argparse
import json
import os

import torch
from datasets import load_dataset
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from torchvision import transforms
from torchvision.transforms.functional import pil_to_tensor
from transformers import CLIPModel, CLIPProcessor

from common import CLASS_NAMES, DATASET, EVAL_PROMPT, load_pipeline

CLIP_MODEL = "openai/clip-vit-large-patch14"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lora_dir", default="outputs/lora")
    p.add_argument("--eval_dir", default="outputs/eval")
    p.add_argument("--n_per_class", type=int, default=50)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--skip_generation", action="store_true")
    return p.parse_args()


_square = transforms.Compose([transforms.Resize(512), transforms.CenterCrop(512)])


def to_uint8(img):
    return pil_to_tensor(_square(img.convert("RGB")))


def generate_variant(pipe, variant, args):
    for label, name in enumerate(CLASS_NAMES):
        out = os.path.join(args.eval_dir, variant, name)
        os.makedirs(out, exist_ok=True)
        for start in range(0, args.n_per_class, args.batch_size):
            idx = [i for i in range(start, min(start + args.batch_size, args.n_per_class))
                   if not os.path.exists(os.path.join(out, f"{i:03d}.png"))]
            if not idx:
                continue
            gens = [torch.Generator(device="cpu").manual_seed(1000 * label + i) for i in idx]
            imgs = pipe([EVAL_PROMPT.format(name)] * len(idx), num_inference_steps=args.steps,
                        guidance_scale=args.guidance, generator=gens).images
            for i, img in zip(idx, imgs):
                img.save(os.path.join(out, f"{i:03d}.png"))
        print(f"[{variant}] generated {name}")


def load_generated(variant, args):
    by_class = {}
    for name in CLASS_NAMES:
        d = os.path.join(args.eval_dir, variant, name)
        files = sorted(f for f in os.listdir(d) if f.endswith(".png"))[: args.n_per_class]
        by_class[name] = [Image.open(os.path.join(d, f)).convert("RGB") for f in files]
    return by_class


def load_real(split):
    ds = load_dataset(DATASET, split=split)
    by_class = {n: [] for n in CLASS_NAMES}
    for ex in ds:
        by_class[CLASS_NAMES[ex["label"]]].append(ex["image"].convert("RGB"))
    return by_class


def inception_scores(fid, kid, real, fake):
    fid.reset()
    kid.reset()
    for imgs, is_real in ((real, True), (fake, False)):
        for i in range(0, len(imgs), 32):
            batch = torch.stack([to_uint8(im) for im in imgs[i:i + 32]])
            fid.update(batch, real=is_real)
            kid.update(batch, real=is_real)
    kid.subset_size = min(len(real), len(fake), 100)
    kid_mean, kid_std = kid.compute()
    return float(fid.compute()), float(kid_mean), float(kid_std)


@torch.no_grad()
def clip_scores(model, processor, device, imgs, label):
    texts = [EVAL_PROMPT.format(n) for n in CLASS_NAMES]
    sims = []
    for i in range(0, len(imgs), 16):
        inputs = processor(text=texts, images=imgs[i:i + 16], return_tensors="pt", padding=True).to(device)
        out = model(**inputs)
        sims.append(out.image_embeds @ out.text_embeds.T)
    sims = torch.cat(sims)
    clip_score = (100 * sims[:, label].clamp(min=0)).mean().item()
    accuracy = (sims.argmax(dim=1) == label).float().mean().item()
    return clip_score, accuracy


def evaluate_set(name, by_class, real_test, fid, kid, clip, processor, clip_device):
    all_fake = [im for n in CLASS_NAMES for im in by_class[n]]
    all_real = [im for n in CLASS_NAMES for im in real_test[n]]
    fid_v, kid_m, kid_s = inception_scores(fid, kid, all_real, all_fake)
    result = {"FID": fid_v, "KID_mean": kid_m, "KID_std": kid_s, "per_class": {}}
    scores, accs = [], []
    for label, cname in enumerate(CLASS_NAMES):
        _, ck_m, ck_s = inception_scores(fid, kid, real_test[cname], by_class[cname])
        cs, acc = clip_scores(clip, processor, clip_device, by_class[cname], label)
        result["per_class"][cname] = {"KID_mean": ck_m, "KID_std": ck_s, "CLIP_score": cs, "CLIP_accuracy": acc}
        scores.append(cs)
        accs.append(acc)
    result["CLIP_score"] = sum(scores) / len(scores)
    result["CLIP_accuracy"] = sum(accs) / len(accs)
    print(f"[{name}] FID={fid_v:.1f} KID={kid_m * 1000:.2f}e-3 "
          f"CLIP={result['CLIP_score']:.2f} acc={result['CLIP_accuracy']:.3f}")
    return result


def main():
    args = parse_args()

    if not args.skip_generation:
        pipe = load_pipeline(args.lora_dir)
        pipe.disable_lora()
        generate_variant(pipe, "base", args)
        pipe.enable_lora()
        generate_variant(pipe, "lora", args)
        del pipe

    # torchmetrics FID/KID use float64, which MPS does not support.
    metric_device = "cuda" if torch.cuda.is_available() else "cpu"
    fid = FrechetInceptionDistance(feature=2048).to(metric_device)
    kid = KernelInceptionDistance(feature=2048, subset_size=50).to(metric_device)
    clip_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    clip = CLIPModel.from_pretrained(CLIP_MODEL).to(clip_device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL)

    real_test = load_real("test")
    real_train = load_real("train")

    results = {
        "real_train (reference)": evaluate_set("real_train", real_train, real_test, fid, kid,
                                               clip, processor, clip_device),
        "base": evaluate_set("base", load_generated("base", args), real_test, fid, kid,
                             clip, processor, clip_device),
        "lora": evaluate_set("lora", load_generated("lora", args), real_test, fid, kid,
                             clip, processor, clip_device),
    }

    path = os.path.join(args.eval_dir, "metrics.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n| Model | FID ↓ | KID ×1e3 ↓ | CLIP score ↑ | CLIP class acc ↑ |")
    print("|---|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {r['FID']:.1f} | {r['KID_mean'] * 1000:.2f} ± {r['KID_std'] * 1000:.2f} "
              f"| {r['CLIP_score']:.2f} | {r['CLIP_accuracy']:.3f} |")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
