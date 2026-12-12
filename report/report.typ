#let authors = "Anas Benmsatef"

#set document(title: "LoRA Fine-Tuning of Stable Diffusion 1.5 for Food Image Generation")
#set page(paper: "a4", margin: (x: 1.7cm, top: 1.5cm, bottom: 1.6cm), numbering: "1")
#set text(font: "New Computer Modern", size: 9.8pt, lang: "en")
#set par(justify: true, leading: 0.55em, spacing: 0.75em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => block(above: 1em, below: 0.55em, text(size: 11.5pt, it))
#show heading.where(level: 2): it => block(above: 0.8em, below: 0.45em, text(size: 10pt, it))
#show figure: set block(above: 0.9em, below: 0.9em)
#show figure.caption: set text(size: 8.5pt)
#set figure(gap: 0.5em)
#set table(stroke: none, inset: (x: 5pt, y: 2.6pt))
#show table: set text(size: 8.5pt)
#set math.equation(numbering: "(1)")

#align(center)[
  #text(size: 15pt, weight: "bold")[Fine-Tuning Stable Diffusion 1.5 with LoRA \ for Text-to-Image Generation of Food Photographs]
  #v(0.3em)
  #text(size: 10pt)[#authors]
  #v(0.1em)
  #text(size: 9pt)[AI54 – Image-Based Generative Models · UTBM · December 2026]
]

#v(0.4em)
#block(inset: (x: 1.2cm))[
  #set par(justify: true)
  #text(size: 9pt)[
    *Abstract.* We adapt Stable Diffusion 1.5, a pretrained latent text-to-image diffusion model, to generate photographs of three dishes (pizza, steak and sushi) in the visual style of a small real-world food dataset. Instead of updating the 861 M parameters of the denoising U-Net, we train Low-Rank Adaptation (LoRA) matrices inserted into its attention layers, i.e. 1.6 M parameters (0.19 %). Training uses 450 labelled images with template-generated captions and runs on a consumer laptop GPU (Apple Silicon, 16 GB unified memory). On a held-out set of 150 real images, the fine-tuned model reduces the Kernel Inception Distance from 41.5 to 23.6 (×10#super[−3]) and the Fréchet Inception Distance from 153.0 to 121.8 compared with the base model, while text–image alignment measured with CLIP is preserved.
  ]
]

= Introduction

Large text-to-image diffusion models generate convincing images of everyday objects, but their outputs follow the aesthetic of their web-scale training data: food is typically rendered as glossy, studio-like advertising imagery. Many applications, such as augmenting a classification dataset, instead need images that match a specific target distribution, for example amateur photographs taken in restaurants.

The goal of this project is to fine-tune a generative model for this narrow domain: given a prompt such as _"a photo of sushi"_, generate images that look like they were drawn from our food dataset rather than from the generic prior of the model. We choose Stable Diffusion 1.5 (SD 1.5) @rombach as base model because it is open, well documented and small enough for consumer hardware, and Low-Rank Adaptation (LoRA) @lora as fine-tuning method because it trains a tiny fraction of the weights, which keeps memory requirements low and limits the risk of destroying the knowledge of the pretrained model. Our contributions are (i) a complete, reproducible training and evaluation pipeline built on PyTorch and Hugging Face `diffusers`/`peft`, with an offline web interface for generation, (ii) a quantitative comparison of the base and fine-tuned models with FID, KID and CLIP-based metrics against held-out real images, and (iii) a qualitative analysis with fixed prompts across checkpoints, together with label and memorisation checks.

= Dataset

We use the `pizza_steak_sushi` dataset (Hugging Face Hub), a three-class subset of the Food-101 benchmark @food101. Food-101 contains user-uploaded photographs of dishes, so the images are deliberately "in the wild": variable lighting, cluttered backgrounds, packaging, partial views and compression artefacts. Every image is rescaled so that its longest side is 512 pixels, which matches the native resolution of SD 1.5. The training split contains 450 images (154 pizza, 146 steak, 150 sushi) and the test split 150 images (46 pizza, 58 steak, 46 sushi). The test split is never used for training; it serves exclusively as the reference distribution for evaluation.

The dataset only provides class labels, whereas a text-to-image model needs captions. We therefore generate a caption for every sample on the fly by drawing one of five templates at random: _"a photo of {c}"_, _"a close-up photo of {c}"_, _"a photo of a plate of {c}"_, _"a delicious serving of {c}"_ and _"{c}, food photography"_, where _{c}_ is the class name. Varying the wording prevents the adapter from binding the style to a single exact prompt. Pre-processing resizes the shorter side to 512 px, takes a 512×512 centre crop and applies a random horizontal flip as augmentation; pixel values are normalised to $[-1, 1]$.

*Caption checks.* Since every caption is derived from the label, a wrong label means a wrong caption. We inspected images of each class manually and, to cover the whole training set, classified all 450 images zero-shot with CLIP ViT-L/14 against the three prompts _"a photo of {c}"_. CLIP agrees with 447 labels; the three disagreements are genuine annotation errors (@fig:captions): French fries and a cup of tea labelled _pizza_, and a pan-fried dish labelled _sushi_. This is consistent with Food-101, whose training images were deliberately left uncleaned @food101. We kept these images to train on the dataset as distributed, as they represent 0.7 % of the samples. A second limitation is that the captions name the dish but say nothing about the scene (box, plate, table, lighting); all of this context is therefore absorbed by the class word itself, which we examine in @sec:qual.

#figure(
  placement: auto,
  image("figures/captions.jpg", width: 100%),
  caption: [Caption checks. Green: correctly labelled training images with an example of a generated caption. Red: the three images on which the CLIP label check disagrees; each is mislabelled in the dataset.],
) <fig:captions>

= Model Architecture

*Latent diffusion.* SD 1.5 is a latent diffusion model @rombach composed of three networks (@fig:arch). A variational autoencoder (VAE) @vae compresses a 512×512×3 image $x$ into a latent $z_0 = cal(E)(x)$ of size 64×64×4 (a factor 48 reduction) and its decoder maps latents back to pixels. A CLIP ViT-L/14 text encoder @clip turns the prompt into 77 token embeddings of dimension 768. The denoiser is a U-Net @unet with 861 M parameters, built from residual blocks and transformer blocks; each transformer block contains a self-attention layer (image features attend to each other) and a cross-attention layer, where queries come from the image features and keys/values from the text embeddings, which is how the prompt conditions the image.

*Diffusion objective.* Following DDPM @ddpm, a forward process gradually corrupts the latent with Gaussian noise over $T = 1000$ steps, $z_t = sqrt(macron(alpha)_t) z_0 + sqrt(1 - macron(alpha)_t) epsilon$ with $epsilon tilde cal(N)(0, I)$. The U-Net $epsilon_theta$ is trained to predict the added noise from the noisy latent, the timestep and the text condition $c$:
$ cal(L) = EE_(z_0, c, epsilon, t) [ norm(epsilon - epsilon_theta (z_t, t, c))^2 ]. $ <eq:loss>
At inference, generation starts from pure noise $z_T$ and iteratively removes the predicted noise; the final latent is decoded by the VAE.

#figure(
  placement: auto,
  image("figures/architecture.png", width: 100%),
  caption: [Training-time view of SD 1.5 with LoRA. The VAE, text encoder and U-Net weights are frozen; only the low-rank matrices inserted in the U-Net attention projections are optimised with the noise-prediction loss of @eq:loss.],
) <fig:arch>

*Low-Rank Adaptation.* LoRA @lora freezes a pretrained weight matrix $W_0 in RR^(d times k)$ and learns an additive update constrained to have low rank:
$ W' = W_0 + alpha / r B A, quad B in RR^(d times r), A in RR^(r times k), r << min(d, k). $ <eq:lora>
$A$ is initialised with Gaussian noise and $B$ with zeros, so the adapted model is exactly the base model at the start of training. We insert LoRA matrices with rank $r = 8$ and scaling $alpha = 8$ into the query, key, value and output projections of every self- and cross-attention layer of the U-Net. This amounts to *1,594,368 trainable parameters, 0.19 % of the U-Net*; the VAE, the text encoder and all original U-Net weights remain frozen. Adapting the attention projections is a natural choice: cross-attention controls how the text tokens influence the image, and self-attention controls global appearance and composition. We use rank 8 rather than a larger rank such as 64: with only 450 images, a small rank limits the capacity of the adapter and thus the risk of memorising individual photographs, and a style shift is a low-dimensional change that does not require more capacity.

*What is stored on disk.* No copy of the base model is saved. Each checkpoint (every 500 steps) and the final adapter consist only of the LoRA matrices in the `diffusers` format (`pytorch_lora_weights.safetensors`, 6.4 MB in fp32), which are loaded on top of the public SD 1.5 weights at inference. The run directory also holds the loss log (CSV) and the validation images; prompts, seeds and sampler settings of all evaluation images are recorded in JSON manifests.

= Training Procedure

Training follows @eq:loss: each image is encoded by the frozen VAE, a timestep $t$ is sampled uniformly in $[0, 999]$, noise is added according to the DDPM schedule of SD 1.5, and the MSE between the true and predicted noise is back-propagated into the LoRA parameters only. Hyperparameters are listed in @tab:hparams. Because only one 512×512 sample fits comfortably in memory with full-precision weights, we accumulate gradients over four samples to obtain an effective batch size of 4. The 1,500 optimiser steps correspond to 6,000 samples, i.e. about 13 epochs over the training set. We do not pre-compute a cache of latents and text features: each image is encoded at every visit, the latent is _sampled_ from the VAE posterior, and the caption template is redrawn. A feature cache would be faster but would freeze one flip and one caption per image (and become invalid whenever the resolution, a caption or the text encoder changes), removing the augmentations we rely on.

#place(auto, float: true, clearance: 1em, grid(
  columns: (1fr, 1fr),
  gutter: 0.6cm,
  [
    #figure(
      table(
        columns: 2,
        align: (left, left),
        table.hline(),
        table.header([*Setting*], [*Value*]),
        table.hline(stroke: 0.5pt),
        [Base model], [SD 1.5 (`stable-diffusion-v1-5`)],
        [LoRA rank / $alpha$], [8 / 8, attention q, k, v, out],
        [Trainable parameters], [1.59 M (0.19 % of U-Net)],
        [Optimiser], [AdamW, weight decay $10^(-2)$],
        [Learning rate], [$10^(-4)$, 100 warm-up steps, cosine],
        [Batch size], [1 × 4 grad. accumulation],
        [Steps / epochs], [1,500 / ≈ 13],
        [Gradient clipping], [max norm 1.0],
        [Resolution], [512 × 512],
        [Precision], [fp32 (MPS backend)],
        [Hardware], [Apple Silicon, 16 GB unified memory],
        table.hline(),
      ),
      caption: [Training configuration.],
    ) <tab:hparams>
  ],
  [
    #figure(
      image("figures/loss.png", width: 100%),
      caption: [Training loss (per step and 50-step moving average) and learning-rate schedule.],
    ) <fig:loss>
  ],
))

*Hardware and implementation.* The pipeline is implemented with PyTorch, `diffusers`, `peft` and `accelerate`, and targets consumer GPUs with 8–16 GB of memory. On a CUDA GPU it uses fp16 mixed precision with fp32 LoRA weights; our run used an Apple Silicon laptop through PyTorch's Metal (MPS) backend, where half-precision training is not reliable, so all computations were done in fp32. One optimiser step took about 8 s, i.e. roughly 3.5 hours of compute for the whole run. Every 250 steps the script generates one image per class with a fixed seed to monitor progress, and the adapter is checkpointed every 500 steps (used in @sec:qual).

*Loss behaviour.* The loss curve in @fig:loss is essentially flat around 0.17 after the first steps. This is expected for diffusion fine-tuning and is not an absence of learning: the pretrained U-Net already predicts noise accurately, and the per-sample loss is dominated by the randomly drawn timestep, which masks the small improvement brought by the adapter. A lower denoising loss would not prove better images or prompt adherence either, so progress is assessed with fixed-prompt samples and distribution-level metrics.

*Inference application.* We built a local Gradio web interface in which the user types a prompt and receives the images in the browser. It exposes the seed, number of images and denoising steps, guidance scale, negative prompt, and a LoRA strength $lambda$ that scales the update of @eq:lora to $W_0 + lambda alpha / r B A$ ($lambda = 0$ gives the base model); an option renders the base model with the same seed beside each result. It runs fully offline (weights read from the local cache, server bound to the local machine), at about 30 s per image.

= Evaluation

== Protocol and metrics

For each model, base SD 1.5 and SD 1.5 + LoRA, we generate 50 images per class with the prompt _"a photo of {c}"_, using the DPM-Solver++ sampler @dpmsolver with 30 steps and classifier-free guidance @cfg of scale 7.5. Both models use the same seeds, so each pair of images differs only by the adapter. The 150 generated images of each model are compared with the 150 real test images using four metrics:

- *FID* @fid (lower is better): Fréchet distance between Gaussians fitted to the 2048-dimensional Inception-v3 features of real and generated images. It measures realism and diversity jointly, but it is strongly biased upwards for small sample sizes @kid, so absolute values are only comparable within this study.
- *KID* @kid (lower is better): squared maximum mean discrepancy between the same Inception features with a cubic polynomial kernel. Its estimator is unbiased, so it is reliable with about 150 images; we report mean ± std over 100 random subsets and use it as our *primary metric*, overall and per class (≈ 50 images per class).
- *CLIP score* @clipscore (higher is better): 100 × cosine similarity between the CLIP ViT-L/14 embeddings of an image and its prompt; it measures text–image alignment, not realism.
- *CLIP class accuracy*: zero-shot classification of each image among the three prompts _"a photo of {pizza, steak, sushi}"_, as a sanity check that the requested dish is produced.

As a reference, the same metrics are computed between the 450 real training images and the test images; this approximates the best score attainable by a model that perfectly matches the data distribution.

== Quantitative results

#place(auto, float: true, clearance: 1em, grid(
  columns: (1.15fr, 1fr),
  gutter: 0.5cm,
  align: horizon,
  [
    #figure(
      table(
        columns: 5,
        align: (left, center, center, center, center),
        table.hline(),
        table.header([*Images*], [*FID* ↓], [*KID* ×10#super[−3] ↓], [*CLIP* ↑], [*Acc.*]),
        table.hline(stroke: 0.5pt),
        [Real train (ref.)], [77.8], [1.1 ± 1.4], [23.71], [99.3 %],
        table.hline(stroke: 0.3pt),
        [Base SD 1.5], [153.0], [41.5 ± 3.0], [25.20], [100 %],
        [*SD 1.5 + LoRA*], [*121.8*], [*23.6 ± 2.4*], [*25.67*], [100 %],
        table.hline(),
      ),
      caption: [Comparison against the 150 held-out test images (150 generated images per model).],
    ) <tab:results>
  ],
  [
    #figure(
      image("figures/kid.png", width: 82%),
      caption: [Per-class KID (mean ± std over subsets).],
    ) <fig:kid>
  ],
))

@tab:results summarises the results. The adapter reduces KID by *43 %* (41.5 → 23.6) and FID by *20 %* (153.0 → 121.8); the KID improvement is about six times larger than the subset standard deviations, so it is not explained by sampling noise. The gain holds for every class (@fig:kid): KID drops by 49 % for steak (92.0 → 46.5), 35 % for pizza (66.7 → 43.6) and 27 % for sushi (118.0 → 85.9). Sushi remains the hardest class for both models, which is consistent with its larger intra-class variability (nigiri, maki, sashimi, mixed platters). At the same time, prompt alignment is preserved: the CLIP score slightly increases (25.20 → 25.67) and every generated image is classified as the requested dish. Real photographs obtain a *lower* CLIP score (23.71) than generated ones: guided diffusion produces prototypical depictions of the prompt, whereas real photographs contain packaging, partial views and other dishes. CLIP score thus measures prompt alignment rather than realism, and the class accuracy, saturated at 100 %, is only a sanity check.

== Qualitative results: fixed prompts across checkpoints <sec:qual>

To compare like with like, we render five fixed prompts with the same two seeds, sampler and guidance for the base model and for the checkpoints at 500, 1,000 and 1,500 steps (@fig:fixed). Three prompts are the familiar training prompts; one places a training class in a novel scene (_"a photo of sushi on a wooden table at the beach"_); the last asks for a class never seen in training (_"a photo of a burger"_), which acts as a control for style leakage since our captions contain no separate trigger word.

#figure(
  placement: auto,
  image("figures/fixed_prompts.jpg", width: 66%),
  caption: [Fixed prompts and seed (seed 7, DPM-Solver++, 30 steps, guidance 7.5) for the base model and three LoRA checkpoints. Columns 1–3: training prompts _"a photo of {c}"_; column 4: novel scene; column 5: class absent from the training data.],
) <fig:fixed>

*Where the style becomes consistent.* The largest change happens before step 500; steps 1,000 and 1,500 are nearly identical, so the adapter has converged and 1,500 steps are sufficient. The base model produces close-up, studio-like images (a glossy steak on a dark background, a perfectly aligned grid of maki). The adapted model moves to a restaurant-table viewpoint with everyday crockery, glasses and side dishes, flatter on-camera lighting and mixed sushi platters (nigiri and maki), which matches the training photos. Pizza changes least, because the base model already draws a pizza in its delivery box for this seed; the adapter only alters colour and texture.

*Where it drifts.* The scene context learned from the data is attached to the class words and leaks beyond them. For the unseen burger prompt, the adapter adds the same restaurant setting (plates, glass, fries) and, for seed 7, degrades the burger into a sauce-covered patty from step 1,000; with seed 8 the burger is preserved but the fries are replaced by an unidentifiable round object. Steak and burger also converge to a similar layout (glass at top left, side plate at the top), a sign of reduced compositional diversity. The novel scene is followed only partially: the wooden table is kept, while the beach is ignored by the base model for both seeds and appears only at step 1,500 for seed 8. Colours become warmer and less saturated across all prompts, as in the dataset.

== Memorisation check

A model fine-tuned for 13 epochs on 450 images could reproduce training photographs. For each of the 150 LoRA images of @tab:results, we compute the cosine similarity to its nearest neighbour among the 450 training images in the CLIP ViT-L/14 embedding space, and compare it with the same statistic for the base model and for the 150 real test images, which by construction are not copies (@fig:memo). LoRA images are on average slightly closer to the training set (mean 0.910 vs 0.887 for the base model), as expected from a model that has adapted to its style, but remain within the range of real test photographs (mean 0.894, maximum 0.959). No LoRA image exceeds 0.95 (versus 3.3 % of real test images), and the closest pairs show the same dish in a different composition rather than a copy. Since a global embedding would miss copied local details (a specific plate or logo), a patch-level comparison would be a stricter test.

#figure(
  image("figures/memorisation.jpg", width: 80%),
  caption: [Left: distribution of the cosine similarity between each image and its nearest training image (CLIP ViT-L/14). Right: the two most similar LoRA images and their nearest training images.],
) <fig:memo>

= Discussion and Limitations

*Evaluation size.* With 46–58 test images per class, FID is unreliable in absolute terms; our conclusions rest on KID and on the consistency of the gain across classes. More test data and several training seeds would give proper confidence intervals.

*Remaining gap.* The fine-tuned model is much closer to the data than the base model, but still far from the real-image reference (KID 23.6 vs 1.1). Part of the gap is intrinsic to SD 1.5 (characteristic textures and compositions); part could be reduced with more data, a higher rank or adapting the text encoder.

*No hyperparameter search.* We trained a single configuration; natural ablations are the rank (8 vs 64), a quantitative evaluation of intermediate checkpoints, and simple versus varied captions.

*Captions and style leakage.* Because the captions only name the dish, the adapter binds the whole scene to the class words and leaks it to other food prompts (@sec:qual). A rare trigger token (as in DreamBooth), richer captions describing the scene, or a prior-preservation loss on generic food images would make the style controllable and protect unrelated concepts.

= Conclusion

We fine-tuned Stable Diffusion 1.5 with LoRA to generate pizza, steak and sushi photographs that match a small real-world food dataset. Training only 0.19 % of the U-Net parameters on 450 images, on a consumer laptop, was enough to cut the Kernel Inception Distance to held-out real images by 43 % and the Fréchet Inception Distance by 20 %, with a visible shift from stock-photo aesthetics towards amateur restaurant photography, without losing prompt alignment and without copying training images. The main weakness is that the learned scene context leaks to other food prompts, a direct consequence of label-only captions. The adapter is usable through an offline web interface, and parameter-efficient fine-tuning proves a practical way to specialise large generative models on limited data and hardware.

#set text(size: 7pt)
#set par(spacing: 0.3em, leading: 0.45em)
#bibliography("refs.yml", title: "References", style: "ieee")
