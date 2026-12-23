# Gallery

Samples from models trained with Dew. [Diffusion training](guides/diffusion.md) and [Recipes](recipes.md) describe how to train one, and [Diffusion processes and solvers](concepts/diffusion.md) the samplers named below.

## Text-to-image, 176M hybrid DiT

A 176M-parameter text-to-image model at 256×256, trained with Dew. Weights: [`dewml/hybrid-dit-176m`](https://huggingface.co/dewml/hybrid-dit-176m).

Each image is captioned with its prompt. The [manifest](../site/public/examples/curated/manifest.json) records the actual seed, solver, guidance and batch context for reproducing each draw; settings differ between images.

<div class="curated-gallery">

<figure><img src="../site/public/examples/curated/p0_k5.webp" width="256" height="256" alt="green and purple northern lights reflected in a frozen lake, snowy mountains at night, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>green and purple northern lights reflected in a frozen lake, snowy mountains at night, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p0_k28.webp" width="256" height="256" alt="green and purple northern lights reflected in a frozen lake, snowy mountains at night, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>green and purple northern lights reflected in a frozen lake, snowy mountains at night, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p0_k32.webp" width="256" height="256" alt="green and purple northern lights reflected in a frozen lake, snowy mountains at night, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>green and purple northern lights reflected in a frozen lake, snowy mountains at night, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p0_k54.webp" width="256" height="256" alt="green and purple northern lights reflected in a frozen lake, snowy mountains at night, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>green and purple northern lights reflected in a frozen lake, snowy mountains at night, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p1_k50.webp" width="256" height="256" alt="a mountain lake reflecting snowy peaks, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a mountain lake reflecting snowy peaks, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p1_k28.webp" width="256" height="256" alt="a mountain lake reflecting snowy peaks, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a mountain lake reflecting snowy peaks, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p1_k54.webp" width="256" height="256" alt="a mountain lake reflecting snowy peaks, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a mountain lake reflecting snowy peaks, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p1_k59.webp" width="256" height="256" alt="a mountain lake reflecting snowy peaks, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a mountain lake reflecting snowy peaks, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p2_k61.webp" width="256" height="256" alt="a waterfall in a lush green forest, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a waterfall in a lush green forest, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p2_k3.webp" width="256" height="256" alt="a waterfall in a lush green forest, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a waterfall in a lush green forest, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p2_k54.webp" width="256" height="256" alt="a waterfall in a lush green forest, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a waterfall in a lush green forest, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p2_k32.webp" width="256" height="256" alt="a waterfall in a lush green forest, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a waterfall in a lush green forest, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p3_k3.webp" width="256" height="256" alt="a lighthouse on a rocky coast at sunset, dramatic waves and golden light, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a lighthouse on a rocky coast at sunset, dramatic waves and golden light, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p3_k44.webp" width="256" height="256" alt="a lighthouse on a rocky coast at sunset, dramatic waves and golden light, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a lighthouse on a rocky coast at sunset, dramatic waves and golden light, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p3_k60.webp" width="256" height="256" alt="a lighthouse on a rocky coast at sunset, dramatic waves and golden light, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a lighthouse on a rocky coast at sunset, dramatic waves and golden light, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p3_k5.webp" width="256" height="256" alt="a lighthouse on a rocky coast at sunset, dramatic waves and golden light, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a lighthouse on a rocky coast at sunset, dramatic waves and golden light, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p4_k50.webp" width="256" height="256" alt="a canyon with towering red rock cliffs and a winding river at sunset, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a canyon with towering red rock cliffs and a winding river at sunset, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p4_k54.webp" width="256" height="256" alt="a canyon with towering red rock cliffs and a winding river at sunset, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a canyon with towering red rock cliffs and a winding river at sunset, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p4_k3.webp" width="256" height="256" alt="a canyon with towering red rock cliffs and a winding river at sunset, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a canyon with towering red rock cliffs and a winding river at sunset, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p4_k32.webp" width="256" height="256" alt="a canyon with towering red rock cliffs and a winding river at sunset, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a canyon with towering red rock cliffs and a winding river at sunset, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p5_k60.webp" width="256" height="256" alt="a snowy mountain village at dusk, warm glowing windows and blue snow, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a snowy mountain village at dusk, warm glowing windows and blue snow, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p5_k61.webp" width="256" height="256" alt="a snowy mountain village at dusk, warm glowing windows and blue snow, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a snowy mountain village at dusk, warm glowing windows and blue snow, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p5_k44.webp" width="256" height="256" alt="a snowy mountain village at dusk, warm glowing windows and blue snow, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a snowy mountain village at dusk, warm glowing windows and blue snow, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

<figure><img src="../site/public/examples/curated/p5_k3.webp" width="256" height="256" alt="a snowy mountain village at dusk, warm glowing windows and blue snow, vivid colors, dramatic lighting, highly detailed" loading="lazy" decoding="async" /><figcaption>a snowy mountain village at dusk, warm glowing windows and blue snow, vivid colors, dramatic lighting, highly detailed</figcaption></figure>

</div>

## Unconditional models

These two grids come from unconditional models trained on Oxford Flowers 102 with earlier versions of Dew, whose scheduler names appear in the settings.

### DDPM sampling

This grid used DDPM sampling for 1,000 steps, with `CosineNoiseScheduler` for both training and inference.

| Setting | Recorded value |
| --- | --- |
| Dataset | Oxford Flowers 102 |
| Batch size | 16 |
| Image size | 64 × 64 |
| Training epochs | 1,000 |
| Steps per epoch | 511 |
| Embedding features | 256 |
| Feature depths | `[64, 128, 256, 512]` |
| Attention configuration | Five entries, each `{"heads": 4}` |
| Residual blocks | 2 |
| Middle residual blocks | 1 |

![unconditional Oxford Flowers grid using 1000-step DDPM sampling](assets/gallery/ddpm2.png)

### Heun sampling

This grid used a 10-step Heun sampler, which evaluates the model twice on each interval: once to predict and once to correct.

| Setting | Recorded value |
| --- | --- |
| Dataset | Oxford Flowers 102 |
| Batch size | 16 |
| Image size | 64 × 64 |
| Training epochs | 1,000 |
| Steps per epoch | 511 |
| Training noise schedule | `EDMNoiseScheduler` |
| Inference noise schedule | `KarrasVENoiseScheduler` |

![unconditional Oxford Flowers grid using 10-step Heun sampling](assets/gallery/heun.png)

Each dataset has its own license and access conditions. [Papers and attribution](references.md) lists the research and the upstream implementations behind these methods.
