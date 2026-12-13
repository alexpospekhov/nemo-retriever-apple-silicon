---
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
base_model: nvidia/nemotron-page-elements-v3
base_model_relation: quantized
pipeline_tag: object-detection
library_name: coreai
language:
  - en
tags:
  - coreai
  - aimodel
  - apple-silicon
  - ane
  - on-device
  - document-layout
  - yolox
  - object-detection
thumbnail: https://huggingface.co/alexpospekhov/Nemotron-Page-Elements-v3-Apple-Silicon-ANE/resolve/main/assets/showcase-yolox-ane-arxiv.png
---

# Nemotron Page Elements v3 on Apple Neural Engine

<p align="center">
  <a href="https://github.com/alexpospekhov/nemo-retriever-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-nemotron-retriever-on-apple-neural-engine-6b1e413f1c25be2686605b4d">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/nemotron-page-elements-v3">Base Model</a> |
  <a href="https://huggingface.co/papers/2107.08430">Paper (arXiv:2107.08430)</a>
</p>

Native Apple Core AI Neural Engine conversion of [nvidia/nemotron-page-elements-v3](https://huggingface.co/nvidia/nemotron-page-elements-v3), a 54.15M parameter YOLOX document layout detector at 1024x1024 resolution. Runs 100% on the 16-core Apple Neural Engine in a single fused ANE region with 0% Metal GPU usage, executing 2.21x faster than the M3 Max 40-core GPU with exact 23/23 bounding-box agreement vs PyTorch FP32 on the reference page.

<img src="./assets/showcase-yolox-ane-arxiv.png" alt="Live nemotron-page-elements-v3 Core AI FP16 ANE detections on arXiv 2406.08085 page 3 matching PyTorch FP32 with IoU 0.97 to 1.00" />

## What changed during porting

1. Stopped the compiled graph at the three raw 4D NCHW FPN feature maps (p3, p4, and p5) and decoded the 21,504-anchor grid on the host in 0.2 ms. Exporting the flattened 1x21504x11 head exceeds the Apple Neural Engine 16,384 axis cap.
2. Compiled ahead-of-time for both Neural Engine and Metal GPU targets via coreai-build 3610.5.4 for macOS 27.3.
3. Verified exact box-for-box parity across all 23 detections on the reference page and verified all 236,544 decoded output elements against an independent IEEE-754 double-precision FP64 oracle.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (48 GB unified memory, macOS 27.3 RC) at 1024x1024 RGB input resolution across 236,544 output values.

| Variant | Size (MB) | p10 (ms) | Median (ms) | SNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Core AI ANE FP16 | 111.3 | 35.24 | 42.53 | 37.98 |
| Core AI GPU FP16 | 108.4 | 68.78 | 94.03 | 63.88 |
| Core ML 9 LUT8 (not shipped) | 55.0 | 99.31 | 101.45 | 16.50 |

Core AI ANE FP16 reaches 0.999921 cosine similarity vs FP32, compiles into 1 fused ANE region, and runs 2.21x faster than M3 Max GPU FP16 and 2.39x faster than Core ML 9 8-bit palettized ANE. On real arXiv 2406.08085 page 3 (49.2 ms live single page vs 42.5 ms 20-iteration warmed median), ANE matches PyTorch FP32 across all 6/6 detections at >= 0.40 confidence (4 layout classes: chart, table, title, text) with IoU 0.973 to 0.998 and score delta under 0.007.

<img class="block dark:hidden" src="./assets/chart-lut8-split-light.svg" alt="Core AI FP16 ANE vs Core ML 9 LUT8 ANE benchmark showing YOLOX 54M 2.39x speedup" />
<img class="hidden dark:block" src="./assets/chart-lut8-split-dark.svg" alt="Core AI FP16 ANE vs Core ML 9 LUT8 ANE benchmark showing YOLOX 54M 2.39x speedup" />

## Quickstart

```zsh
hf download alexpospekhov/Nemotron-Page-Elements-v3-Apple-Silicon-ANE --local-dir ./Nemotron-Page-Elements-v3-Apple-Silicon-ANE
cd ./Nemotron-Page-Elements-v3-Apple-Silicon-ANE
shasum -a 256 -c SHA256SUMS
```

```python
import asyncio
from coreai.runtime import AIModel, NDArray, SpecializationOptions, ComputeUnitKind

async def detect(image_fp16_1024):
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    model = await AIModel.load("nemotron_page_elements_v3_fp16_ane.h15c.aimodelc", specialization_options=opts)
    fn = model.load_function("main")
    out = await fn({"image": NDArray(image_fp16_1024)})
    return out["p3"].numpy(), out["p4"].numpy(), out["p5"].numpy()
```

Run with USE_OS_COREAI=1 on M3 Max (h15c, macOS 27.3+) and coreai-core 1.0.0. Standalone runners, benchmarks, and sibling ports live in [nemo-retriever-apple-silicon](https://github.com/alexpospekhov/nemo-retriever-apple-silicon).

## Limitations and what failed

- Core AI weight INT8 quantization and 8-bit LUT palettization fail offline ANE compilation (`aneCompileStatus=1`) on 3x3 convolutions under coreai-build 3610.5.4.
- Core ML 9 8-bit grouped-channel palettization shrinks disk size to 55.0 MB, but spills 11 ops to GPU and 2 to CPU, slowing latency to 101.45 ms and dropping SNR to 16.50 dB (0.988974 cosine). Use Core AI ANE FP16 for layout detection.
- Ships compiled Core AI .h15c.aimodelc packages only; zero pickle files.

## Credits and license

Original model and trained weights by NVIDIA Corporation ([nvidia/nemotron-page-elements-v3](https://huggingface.co/nvidia/nemotron-page-elements-v3)), governed by the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).

```bibtex
@misc{nvidia2026pageelementsv3,
  title  = {Nemotron Page Elements v3: Document layout object detection},
  author = {NVIDIA Nemotron Retriever Team},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/nemotron-page-elements-v3}
}
```
