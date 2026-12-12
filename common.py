import random

import torch

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DATASET = "Shad0wKillar/pizza_steak_sushi"
CLASS_NAMES = ["pizza", "steak", "sushi"]
EVAL_PROMPT = "a photo of {}"

CAPTION_TEMPLATES = [
    "a photo of {}",
    "a close-up photo of {}",
    "a photo of a plate of {}",
    "a delicious serving of {}",
    "{}, food photography",
]


def make_caption(class_name, mode="varied"):
    if mode == "simple":
        return EVAL_PROMPT.format(class_name)
    return random.choice(CAPTION_TEMPLATES).format(class_name)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pipeline(lora_dir=None, device=None, adapter_name="food"):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    device = device or get_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE_MODEL, dtype=dtype, safety_checker=None, requires_safety_checker=False
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if lora_dir:
        pipe.load_lora_weights(lora_dir, adapter_name=adapter_name)
    pipe = pipe.to(device)
    if device == "mps":
        pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe
