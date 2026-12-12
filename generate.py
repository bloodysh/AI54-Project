"""Generate images with the fine-tuned LoRA, optionally side by side with the base model."""

import argparse
import os

import torch
from PIL import Image

from common import CLASS_NAMES, EVAL_PROMPT, load_pipeline


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--lora_dir", default="outputs/lora")
    p.add_argument("--prompt", default=None, help="Custom prompt; defaults to one prompt per class.")
    p.add_argument("--num_images", type=int, default=4, help="Images per prompt.")
    p.add_argument("--lora_scale", type=float, default=1.0)
    p.add_argument("--compare", action="store_true", help="Also render the base model with the same seeds.")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/generated")
    return p.parse_args()


def make_grid(rows):
    w, h = rows[0][0].size
    grid = Image.new("RGB", (w * len(rows[0]), h * len(rows)), "white")
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            grid.paste(img, (c * w, r * h))
    return grid


def render(pipe, prompt, args):
    gens = [torch.Generator(device="cpu").manual_seed(args.seed + i) for i in range(args.num_images)]
    return pipe([prompt] * args.num_images, num_inference_steps=args.steps,
                guidance_scale=args.guidance, generator=gens).images


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    prompts = [args.prompt] if args.prompt else [EVAL_PROMPT.format(c) for c in CLASS_NAMES]

    pipe = load_pipeline(args.lora_dir)
    pipe.set_adapters(["food"], adapter_weights=[args.lora_scale])

    rows = []
    for prompt in prompts:
        slug = prompt.replace(" ", "_")[:60]
        lora_imgs = render(pipe, prompt, args)
        for i, img in enumerate(lora_imgs):
            img.save(os.path.join(args.out, f"{slug}_lora_{i}.png"))
        if args.compare:
            pipe.disable_lora()
            base_imgs = render(pipe, prompt, args)
            pipe.enable_lora()
            for i, img in enumerate(base_imgs):
                img.save(os.path.join(args.out, f"{slug}_base_{i}.png"))
            rows.append(base_imgs)
        rows.append(lora_imgs)
        print(f"done: {prompt}")

    grid_path = os.path.join(args.out, "grid_compare.png" if args.compare else "grid.png")
    make_grid(rows).save(grid_path)
    print(f"Saved {grid_path}" + (" (rows alternate base / LoRA)" if args.compare else ""))


if __name__ == "__main__":
    main()
