---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/Nemotron-3.5-Embed-1B-BF16
base_model_relation: quantized
pipeline_tag: image-feature-extraction
library_name: coreai
language:
  - multilingual
tags:
  - coreai
  - aimodel
  - apple-silicon
  - ane
  - on-device
  - pixtral
  - vision-encoder
  - multimodal-embedding
thumbnail: https://huggingface.co/alexpospekhov/Nemotron-3.5-Vision-Apple-Silicon-ANE/resolve/main/assets/thumbnail.png
---

# Nemotron-3.5-Embed-1B Pixtral vision tower on Apple Silicon

<p align="center">
  <a href="https://github.com/alexpospekhov/nemo-retriever-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-nemotron-retriever-on-apple-neural-engine-6b1e413f1c25be2686605b4d">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16">Base Model</a> |
  <a href="https://huggingface.co/papers/2612.02850">Paper (arXiv:2612.02850)</a>
</p>

Native Apple Core AI conversion of the 24-layer Pixtral vision tower and spatial-merge multimodal projector (413.79M parameters) from [nvidia/Nemotron-3.5-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16). Encodes a 448x448 document page into 256 merged 2048-dimensional BC1S visual tokens that feed into the S=256 ANE Ministral3 backbone with 0% Metal GPU contention.

<img class="block dark:hidden" src="./assets/chart-vision-ane-light.svg" alt="Nemotron-3.5 Pixtral 24L Vision calibrated FP16 ANE vs GPU vs rejected Core ML LUT8 ablation" />
<img class="hidden dark:block" src="./assets/chart-vision-ane-dark.svg" alt="Nemotron-3.5 Pixtral 24L Vision calibrated FP16 ANE vs GPU vs rejected Core ML LUT8 ablation" />

<img class="block dark:hidden" src="./assets/chart-lut8-split-light.svg" alt="Core ML 9 LUT8 ANE vs Core AI calibrated FP16 ANE split showing Pixtral 24L overflow" />
<img class="hidden dark:block" src="./assets/chart-lut8-split-dark.svg" alt="Core ML 9 LUT8 ANE vs Core AI calibrated FP16 ANE split showing Pixtral 24L overflow" />

## What changed during porting

1. Authored all 24 Pixtral attention and SwiGLU blocks in ANE-native BC1S 1x1 convolution layout with precomputed 2D axial rotary embeddings for the 32x32 patch grid.
2. Replaced `torch.nn.functional.unfold` inside Mistral3PatchMerger with an exact reshape and permute equivalent, matching the upstream Hugging Face projector to 2.91e-5 max absolute error.
3. Applied calibrated FP32-to-FP16 casting via Core AI and compiled ahead-of-time for both 100% Neural Engine and Metal GPU targets with coreai-build 3610.5.4.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (48 GB unified memory, macOS 27.3 RC) on a 448x448 multi-column scientific document page and verified against an independent IEEE-754 double-precision FP64 oracle across 524,288 output elements.

| Variant | Size (MB) | p10 (ms) | Median (ms) | FP64 cosine |
| --- | ---: | ---: | ---: | ---: |
| Core AI ANE FP16 | 832.4 | 239.65 | 247.57 | 0.999792 |
| Core AI GPU FP16 | 828.1 | 138.54 | 174.00 | 0.999996 |

The ANE build reaches 33.79 dB SNR with 0 B swap, 782 MB phys_footprint, and 1 fused ANE region at 4.0 pages/s with 0% GPU. The Metal GPU build reaches 51.44 dB SNR with 23 MB IOAccelerator, 461 MB phys_footprint, and 0 B swap at 5.7 to 7.2 pages/s.

## Quickstart

```zsh
hf download alexpospekhov/Nemotron-3.5-Vision-Apple-Silicon-ANE --local-dir ./Nemotron-3.5-Vision-Apple-Silicon-ANE
cd ./Nemotron-3.5-Vision-Apple-Silicon-ANE
shasum -a 256 -c SHA256SUMS
```

```python
import asyncio
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

async def encode_page(pixel_values_448_fp16):
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    model = await AIModel.load("nemotron35_pixtral_448_fp16_ane.h15c.aimodelc", specialization_options=opts)
    fn = model.load_function("main")
    out = await fn({"pixel_values": NDArray(pixel_values_448_fp16)})
    return out["vision_tokens"].numpy()  # [1, 2048, 1, 256]
```

Run with USE_OS_COREAI=1 on M3 Max (h15c, macOS 27.3+) and coreai-core 1.0.0. Standalone runners, benchmarks, and sibling ports live in [nemo-retriever-apple-silicon](https://github.com/alexpospekhov/nemo-retriever-apple-silicon).

## Limitations and what failed

- Uncalibrated Core ML 9 8-bit palettization shrinks disk size to 419.9 MB and cuts latency to 189.9 ms (1,123 ANE / 51 GPU ops), but uncalibrated FP16 casting overflows deep 24-layer Pixtral activations to 316.8 max absolute error, -29.57 dB SNR, and 0.1709 cosine. Calibrated Core AI FP16 is mandatory for this 24-layer ViT.
- Input bucket is fixed to 448x448 (32x32 patches merged 2x2 into 256 tokens). Higher resolutions such as 896x896 require a separate static export.
- Normalize RGB inputs on the host with Pixtral CLIP statistics (mean 0.48145, 0.45783, 0.40821; std 0.26863, 0.26130, 0.27578) before inference.
- Ships compiled Core AI .h15c.aimodelc packages and processor_config.json only; zero pickle files.

## Credits and license

Original model and trained weights by NVIDIA Corporation ([nvidia/Nemotron-3.5-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16)), licensed under [OpenMDW-1.1](https://openmdw.ai/license/1-1/).

```bibtex
@misc{nvidia2026nemotron35embed,
  title  = {Nemotron-3.5-Embed-1B: Unified multimodal document and text embeddings},
  author = {NVIDIA Nemotron Retriever Team},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16}
}
```
