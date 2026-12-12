"""LoRA fine-tuning of Stable Diffusion 1.5 on the pizza/steak/sushi dataset."""

import argparse
import csv
import math
import os

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from datasets import concatenate_datasets, load_dataset
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from common import BASE_MODEL, CLASS_NAMES, DATASET, EVAL_PROMPT, make_caption


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", default="outputs/lora")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--max_train_steps", type=int, default=1500)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", default="cosine")
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--caption_mode", choices=["simple", "varied"], default="varied")
    p.add_argument("--include_test_split", action="store_true")
    p.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default=None,
                   help="Defaults to fp16 on CUDA and no (fp32) elsewhere.")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--use_8bit_adam", action="store_true", help="CUDA only, requires bitsandbytes.")
    p.add_argument("--checkpointing_steps", type=int, default=500)
    p.add_argument("--validation_steps", type=int, default=250)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_dataset(args, tokenizer):
    splits = ["train", "test"] if args.include_test_split else ["train"]
    ds = load_dataset(DATASET)
    ds = concatenate_datasets([ds[s] for s in splits])

    tf = transforms.Compose([
        transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(args.resolution),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    def preprocess(batch):
        captions = [make_caption(CLASS_NAMES[l], args.caption_mode) for l in batch["label"]]
        batch["pixel_values"] = [tf(img.convert("RGB")) for img in batch["image"]]
        batch["input_ids"] = tokenizer(
            captions, max_length=tokenizer.model_max_length, padding="max_length",
            truncation=True, return_tensors="pt",
        ).input_ids
        return batch

    return ds.with_transform(preprocess)


def collate(examples):
    return {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]).float(),
        "input_ids": torch.stack([e["input_ids"] for e in examples]),
    }


def save_lora(unet, accelerator, path):
    state = convert_state_dict_to_diffusers(get_peft_model_state_dict(accelerator.unwrap_model(unet)))
    StableDiffusionPipeline.save_lora_weights(path, unet_lora_layers=state, safe_serialization=True)


@torch.no_grad()
def run_validation(unet, text_encoder, vae, tokenizer, accelerator, weight_dtype, step, out_dir):
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE_MODEL, unet=accelerator.unwrap_model(unet), text_encoder=text_encoder, vae=vae,
        tokenizer=tokenizer, dtype=weight_dtype, safety_checker=None,
        requires_safety_checker=False,
    ).to(accelerator.device)
    pipe.set_progress_bar_config(disable=True)
    gen = torch.Generator(device="cpu").manual_seed(0)
    os.makedirs(out_dir, exist_ok=True)
    for name in CLASS_NAMES:
        img = pipe(EVAL_PROMPT.format(name), num_inference_steps=30, generator=gen).images[0]
        img.save(os.path.join(out_dir, f"step{step:05d}_{name}.png"))
    del pipe


def plot_loss(csv_path, png_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps, losses = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            losses.append(float(row["loss"]))
    window = 50
    smooth = [sum(losses[max(0, i - window + 1):i + 1]) / len(losses[max(0, i - window + 1):i + 1])
              for i in range(len(losses))]
    plt.figure(figsize=(6, 3.5))
    plt.plot(steps, losses, alpha=0.3, label="loss")
    plt.plot(steps, smooth, label=f"moving avg ({window})")
    plt.xlabel("optimizer step")
    plt.ylabel("MSE (noise prediction)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)


def main():
    args = parse_args()
    if args.mixed_precision is None:
        args.mixed_precision = "fp16" if torch.cuda.is_available() else "no"

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
    )
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = CLIPTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(BASE_MODEL, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")

    for m in (unet, vae, text_encoder):
        m.requires_grad_(False)

    weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.mixed_precision, torch.float32)
    unet.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    unet.add_adapter(LoraConfig(
        r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    ))
    if args.mixed_precision == "fp16":
        cast_training_params(unet, dtype=torch.float32)
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    lora_params = [p for p in unet.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in lora_params)
    n_total = sum(p.numel() for p in unet.parameters())
    accelerator.print(f"Trainable LoRA params: {n_trainable:,} / {n_total:,} UNet params "
                      f"({100 * n_trainable / n_total:.2f}%)")

    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW
    optimizer = optimizer_cls(lora_params, lr=args.learning_rate, weight_decay=1e-2)

    train_ds = build_dataset(args, tokenizer)
    loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.train_batch_size, shuffle=True,
        collate_fn=collate, num_workers=args.num_workers,
    )
    lr_scheduler = get_scheduler(
        args.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )
    unet, optimizer, loader, lr_scheduler = accelerator.prepare(unet, optimizer, loader, lr_scheduler)

    steps_per_epoch = math.ceil(len(loader) / args.gradient_accumulation_steps)
    num_epochs = math.ceil(args.max_train_steps / steps_per_epoch)
    accelerator.print(f"{len(train_ds)} images, {steps_per_epoch} steps/epoch, {num_epochs} epochs, "
                      f"effective batch {args.train_batch_size * args.gradient_accumulation_steps}")

    log_path = os.path.join(args.output_dir, "loss_log.csv")
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "loss", "lr"])

    samples_dir = os.path.join(args.output_dir, "samples")
    if accelerator.is_main_process:
        run_validation(unet, text_encoder, vae, tokenizer, accelerator, weight_dtype, 0, samples_dir)

    global_step = 0
    progress = tqdm(total=args.max_train_steps, disable=not accelerator.is_main_process)
    unet.train()
    while global_step < args.max_train_steps:
        accum_loss = 0.0
        for batch in loader:
            with accelerator.accumulate(unet):
                latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],),
                    device=latents.device,
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                encoder_hidden_states = text_encoder(batch["input_ids"], return_dict=False)[0]

                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states, return_dict=False)[0]
                loss = F.mse_loss(model_pred.float(), noise.float())

                accum_loss += loss.detach().item() / args.gradient_accumulation_steps
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                progress.update(1)
                progress.set_postfix(loss=f"{accum_loss:.4f}")
                log.writerow([global_step, accum_loss, lr_scheduler.get_last_lr()[0]])
                accum_loss = 0.0

                if accelerator.is_main_process:
                    if global_step % args.checkpointing_steps == 0:
                        save_lora(unet, accelerator, os.path.join(args.output_dir, f"checkpoint-{global_step}"))
                    if global_step % args.validation_steps == 0:
                        log_file.flush()
                        run_validation(unet, text_encoder, vae, tokenizer, accelerator,
                                       weight_dtype, global_step, samples_dir)
                        unet.train()

            if global_step >= args.max_train_steps:
                break

    log_file.close()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_lora(unet, accelerator, args.output_dir)
        plot_loss(log_path, os.path.join(args.output_dir, "loss.png"))
        accelerator.print(f"Saved LoRA weights to {args.output_dir}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
