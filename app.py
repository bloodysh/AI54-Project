"""Local web interface for the food LoRA. Runs fully offline on http://127.0.0.1:7860."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import random  # noqa: E402

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from common import load_pipeline  # noqa: E402

LORA_DIR = "outputs/lora"
EXAMPLES = [
    "a photo of pizza",
    "a photo of steak",
    "a photo of sushi",
    "a close-up photo of sushi on a wooden table",
    "a photo of a plate of steak with fries",
]

print("Loading Stable Diffusion 1.5 + LoRA from the local cache...")
pipe = load_pipeline(LORA_DIR)
print("Model ready.")


def run(prompt, negative, seed, steps, guidance, lora_scale, progress):
    def on_step(_pipe, step, _t, kwargs):
        progress((step + 1) / steps)
        return kwargs

    if lora_scale == 0:
        pipe.disable_lora()
    else:
        pipe.enable_lora()
        pipe.set_adapters(["food"], adapter_weights=[lora_scale])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return pipe(prompt, negative_prompt=negative or None, num_inference_steps=steps,
                guidance_scale=guidance, generator=gen, callback_on_step_end=on_step).images[0]


def generate(prompt, negative, num_images, seed, random_seed, steps, guidance, lora_scale, compare,
             progress=gr.Progress()):
    if not prompt.strip():
        raise gr.Error("Please enter a prompt.")
    seed = random.randint(0, 2**31 - 1) if random_seed else int(seed)
    steps = int(steps)
    gallery = []
    for i in range(int(num_images)):
        s = seed + i
        progress(0, desc=f"Image {i + 1}/{int(num_images)} (LoRA)")
        gallery.append((run(prompt, negative, s, steps, guidance, lora_scale, progress),
                        f"LoRA ×{lora_scale:g} · seed {s}"))
        if compare:
            progress(0, desc=f"Image {i + 1}/{int(num_images)} (base model)")
            gallery.append((run(prompt, negative, s, steps, guidance, 0, progress), f"base model · seed {s}"))
    pipe.enable_lora()
    return gallery, seed


with gr.Blocks(title="Food LoRA – Stable Diffusion 1.5") as demo:
    gr.Markdown(
        "# 🍕 Food photo generator\n"
        "Stable Diffusion 1.5 fine-tuned with LoRA on pizza, steak and sushi photographs (Food-101). "
        "Everything runs locally. One image takes about 20–30 s on this laptop."
    )
    with gr.Row():
        with gr.Column(scale=2):
            prompt = gr.Textbox(label="Prompt", value="a photo of sushi", lines=2)
            negative = gr.Textbox(label="Negative prompt (optional)", placeholder="e.g. blurry, text, watermark")
            gr.Examples(EXAMPLES, inputs=prompt)
            with gr.Row():
                num_images = gr.Slider(1, 4, value=1, step=1, label="Number of images")
                lora_scale = gr.Slider(0, 1.5, value=1.0, step=0.1, label="LoRA strength (0 = base model)")
            compare = gr.Checkbox(label="Also generate with the base model (same seed) for comparison")
            with gr.Accordion("Advanced settings", open=False):
                with gr.Row():
                    seed = gr.Number(value=7, precision=0, label="Seed")
                    random_seed = gr.Checkbox(value=True, label="Random seed")
                steps = gr.Slider(10, 50, value=30, step=1, label="Denoising steps")
                guidance = gr.Slider(1, 15, value=7.5, step=0.5, label="Guidance scale")
            button = gr.Button("Generate", variant="primary")
        with gr.Column(scale=3):
            gallery = gr.Gallery(label="Result", columns=2, height=560, object_fit="contain")
            used_seed = gr.Number(label="Seed used", interactive=False)

    inputs = [prompt, negative, num_images, seed, random_seed, steps, guidance, lora_scale, compare]
    button.click(generate, inputs=inputs, outputs=[gallery, used_seed])
    prompt.submit(generate, inputs=inputs, outputs=[gallery, used_seed])

if __name__ == "__main__":
    demo.queue(max_size=8).launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True)
