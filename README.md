<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
    <img src="./assets/hero-light.svg" width="100%" alt="NVIDIA Nemotron Retriever on Apple Neural Engine: Nemotron-3/3.5 Embed, Rerank, Vision, and Page Elements v3 at 100% ANE and 0% GPU">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Apple_Silicon-M3_Max_h15c_ANE-000000?style=flat&logo=apple&logoColor=white" alt="Apple Silicon M3 Max h15c ANE">
  <img src="https://img.shields.io/badge/runtimes-Core_ML_9_LUT8_%7C_Core_AI_ANE-1a7f37?style=flat" alt="Core ML 9 LUT8 and Core AI ANE">
  <img src="https://img.shields.io/badge/GPU_usage-0%25_Metal_contention-0969da?style=flat" alt="Zero Metal GPU contention">
  <a href="https://huggingface.co/alexpospekhov"><img src="https://img.shields.io/badge/Hugging_Face-4_ANE_Ports-ffd21e?style=flat&logo=huggingface&logoColor=000" alt="Hugging Face ANE Ports"></a>
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#live-model-outputs">Live outputs</a> ·
  <a href="#core-ml-9-lut8-vs-core-ai-fp16-on-ane">LUT8 vs FP16</a> ·
  <a href="#what-failed">What failed</a> ·
  <a href="#licenses">Licenses</a>
</p>

# NVIDIA Nemotron Retriever on Apple Neural Engine

Native Apple Neural Engine ports of four NVIDIA Nemotron Retriever models for multilingual RAG, cross-encoder reranking, multimodal document vision, and layout detection: Nemotron-3-Embed-1B, Nemotron-3.5-Rerank-1B, Nemotron-3.5 Vision, and Page Elements v3. Every build runs 100% on the 16-core Apple Neural Engine with 0% Metal GPU usage, keeping the GPU free for local LLM decoding on unified memory Macs.

All outputs were verified against upstream PyTorch FP32 references using independent IEEE-754 float64 cosine similarity and SNR checks, plus live end-to-end tests on a 24-query RU, EN, and ES technical retrieval suite and a real arXiv PDF page. Every package ships with zero CUDA dependencies and zero pickle weight files.

## Models

All measurements were recorded synchronously on one MacBook Pro (Mac15,9, Apple M3 Max, 16-core h15c ANE, 48 GB unified memory) running macOS 27.3 RC, Core ML 9 (coremltools 9.0), and Core AI 1.0 GA (build 3610.5.4).

| Model | Target runtime | Size (MB) | Median (ms) | FP64 cosine |
| --- | --- | ---: | ---: | ---: |
| [Nemotron-3-Embed-1B](./model-cards/Nemotron-3-Embed-1B-Apple-Silicon-ANE/README.md) | Core ML 9 ANE LUT8 | 878.6 | 47.2 | 0.999083 |
| [Nemotron-3.5-Rerank-1B](./model-cards/Nemotron-3.5-Rerank-1B-Apple-Silicon-ANE/README.md) | Core ML 9 ANE LUT8 | 878.6 | 47.2 | 0.999986 |
| [Nemotron-3.5 Vision](./model-cards/Nemotron-3.5-Vision-Apple-Silicon-ANE/README.md) | Core AI ANE FP16 | 832.4 | 247.6 | 0.999792 |
| [Page Elements v3](./model-cards/Nemotron-Page-Elements-v3-Apple-Silicon-ANE/README.md) | Core AI ANE FP16 | 111.3 | 42.5 | 0.999921 |

Static input buckets: sequence length 256 for Nemotron-3-Embed-1B and Nemotron-3.5-Rerank-1B (878.6 MB compiled transformer bodies plus each package's 536.9 MB (512 MiB) mmap FP16 token sidecar), 448x448 for the 413.79M Pixtral 24L vision tower, and 1024x1024 for Page Elements v3. Both 1B text packages also include Core AI ANE FP16 builds (1,748.3 MB body; 83.1 ms embed at 0.999972 cosine, 104.2 ms standalone / 88.0 ms 48-pair rerank at 0.999995 cosine).

## Quickstart

Clone this repository for the standalone runners in [examples/](./examples/), pull any weight package with the `hf` CLI, and verify offline checksums with SHA256SUMS.

```zsh
git clone https://github.com/alexpospekhov/nemo-retriever-apple-silicon.git
cd nemo-retriever-apple-silicon
hf download alexpospekhov/Nemotron-3-Embed-1B-Apple-Silicon-ANE --local-dir ./Nemotron-3-Embed-1B-Apple-Silicon-ANE
(cd ./Nemotron-3-Embed-1B-Apple-Silicon-ANE && shasum -a 256 -c SHA256SUMS)
python3 ./examples/run_nemotron_ane.py \
  --model-dir ./Nemotron-3-Embed-1B-Apple-Silicon-ANE \
  --mode embed \
  --query "HEALPix halo padding on Apple Silicon" \
  --passage "Static two-gather face boundary indexing removes CUDA HEALPix halos."
```

```zsh
hf download alexpospekhov/Nemotron-Page-Elements-v3-Apple-Silicon-ANE --local-dir ./Nemotron-Page-Elements-v3-Apple-Silicon-ANE
(cd ./Nemotron-Page-Elements-v3-Apple-Silicon-ANE && shasum -a 256 -c SHA256SUMS)
USE_OS_COREAI=1 python3 ./examples/run_coreai_model.py \
  ./Nemotron-Page-Elements-v3-Apple-Silicon-ANE/nemotron_page_elements_v3_fp16_ane.h15c.aimodelc \
  --compute ane
```

Prerequisites: Apple Silicon Mac tested on M3 Max 48 GB under macOS 27.3 RC, Python 3.12 with `coremltools` 9.0, `transformers`, or `coreai-core` 1.0.0. Core ML 9 LUT8 packages run on macOS 15+, while Core AI `.h15c.aimodelc` bundles are precompiled for M3 Max (h15c) on macOS 27.3+.

## Live model outputs

### Cross-lingual retrieval matrix: Nemotron-3-Embed-1B (Core ML 9 LUT8 ANE)

Live 24x24 cosine similarity matrix across RU, EN, ES, and RU-EN pairs measured at 48.1 ms on 913 ANE ops with 0% GPU. Core ML 9 LUT8 ANE hits 24/24 or 100.0% Recall@1 at 2048d and 23/24 or 95.8% at Matryoshka 256d for an 8x smaller vector index, while Core AI FP16 ANE hits 100.0% at 2048d, 1024d, and 256d.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/demo-nemotron3-lut8-matrix-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/demo-nemotron3-lut8-matrix-light.svg">
    <img src="./assets/demo-nemotron3-lut8-matrix-light.svg" width="100%" alt="Live Nemotron-3-Embed-1B Core ML 9 LUT8 ANE 24x24 cross-lingual retrieval matrix comparing full 2048d against Matryoshka 256d">
  </picture>
</p>

### Document layout detection: Page Elements v3 (Core AI ANE FP16)

Nemotron Page Elements v3 runs on 100% ANE in 49.2 ms on a live single page of arXiv:2406.08085 p. 3 (1024x1024; 42.5 ms 20-iteration warmed median), matching PyTorch FP32 across all 6/6 detections at >= 0.40 confidence (4 layout classes: chart, table, title, text) with IoU 0.973 to 0.998 and max score delta 0.0069.

<p align="center">
  <img src="./assets/showcase-yolox-ane-arxiv.png" width="100%" alt="Live nemotron-page-elements-v3 Core AI FP16 ANE detections on arXiv 2406.08085 page 3 matching PyTorch FP32">
</p>

## Core ML 9 LUT8 vs Core AI FP16 on ANE

Testing 8-bit grouped-channel palettization (group size 32) head-to-head against calibrated Core AI FP16 on the 16-core h15c Neural Engine exposed two opposite hardware regimes.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/chart-lut8-split-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/chart-lut8-split-light.svg">
    <img src="./assets/chart-lut8-split-light.svg" width="100%" alt="Core ML 9 LUT8 ANE vs Core AI FP16 ANE architectural split across Nemotron 1B, YOLOX 54M, and Pixtral 24L">
  </picture>
</p>

On memory-bandwidth-bound 1x1 BC1S transformers, Core ML 9 LUT8 wins decisively. Both Nemotron-3-Embed-1B and Nemotron-3.5-Rerank-1B drop in transformer body size from 1,748.3 MB to 878.6 MB, a 1.99x body reduction (1.42 GB for the LUT8 body plus 536.9 MB (512 MiB) mmap token sidecar; each HF repo also packages the 1,748.3 MB Core AI FP16 build). Latency drops to 47.2 ms across 913 and 909 pure ANE ops with 0 GPU and 0 CPU ops in `MLComputePlan`.

On compute-bound 3x3 convolutions and deep vision transformers, calibrated Core AI FP16 wins. Page Elements v3 slows from 42.5 ms to 101.5 ms and drops from 37.98 dB to 16.50 dB in Core ML 9 LUT8 as 11 ops spill to GPU. Pixtral 24L overflows under uncalibrated Core ML FP16 casting to 0.1709 cosine and -29.57 dB SNR, while Core AI calibrated FP16 holds 0.999792 cosine on ANE and 0.999996 on GPU.

### Cross-lingual retrieval bake-off

Evaluated on a custom 24-query Russian, English, and Spanish technical suite covering RU->EN, EN->RU, EN->EN, and ES->EN with zero Metal GPU contention on the ANE pipelines.

| Pipeline | Target unit | Latency | Recall@1 | NDCG@10 |
| --- | --- | ---: | ---: | ---: |
| Nemotron-3-Embed-1B LUT8 | Core ML 9 ANE | 48.9 ms/doc | 100.0% | 1.0000 |
| Nemotron-3-Embed-1B FP16 | Core AI ANE | 99.1 ms/doc | 100.0% | 1.0000 |
| Nemotron-3.5-Rerank (top-8) | Core AI ANE | 110.1 ms/pair | 100.0% | 1.0000 |
| Qwen3-VL-Embedding-2B | PyTorch MPS GPU | 122.8 ms/doc | 100.0% | 1.0000 |

48 live corpus calls per embedding run; Qwen3-VL-Embedding-2B ran under concurrent Metal load. Nemotron-3.5-Rerank-1B Core ML 9 LUT8 runs 48 live pairs at 50.65 ms/pair median with 0.999986 cosine vs FP32.

## Porting techniques

1. Zero-copy token sidecars: externalizing each 131,072 x 2,048 FP16 token table into a 536.9 MB (512 MiB) memory-mapped binary file removes ANE gather bottlenecks on Nemotron-3-Embed-1B and Nemotron-3.5-Rerank-1B.
2. ANE-native BC1S 1x1 layout: converting bidirectional Ministral3 blocks to `[1, C, 1, S]` convolutions with precomputed RoPE tables eliminates CPU fallbacks across all 909 to 913 ops.
3. Three-scale FPN head export: exporting Page Elements v3 as separate `p3`, `p4`, and `p5` feature pyramids avoids the 16,384 ANE axis ceiling on flattened 21,504-anchor tensors.

## What failed

- Core AI offline ANE quantization: both INT8 and MLIR 8-bit LUT palettization (`coreai.lut_to_dense`) failed AOT ANE compilation with `aneCompileStatus=1` under `coreai-build 3610.5.4` across linear and 3x3 convolution layers.
- Uncalibrated Core ML FP16 on Pixtral 24L: shrinks disk size to 419.9 MB at 189.9 ms, but deep ViT activations overflow to 316.8 max absolute error and -29.57 dB SNR. Calibrated Core AI FP16 is required.
- Flattened YOLOX anchor concatenation: merging 21,504 anchors inside the ANE graph exceeds the 16,384 spatial axis limit; decoding `p3`, `p4`, and `p5` on the host restores full 100% ANE placement.

## Licenses

Each converted weight package retains the exact license of its upstream NVIDIA checkpoint:

- OpenMDW-1.1: `Nemotron-3-Embed-1B`, `Nemotron-3.5-Embed-1B` (Pixtral vision tower), `Nemotron-3.5-Rerank-1B`
- NVIDIA Open Model License: `nemotron-page-elements-v3`

All original model architectures, training corpora, and base weights belong to NVIDIA Corporation and their respective authors. Scripts and benchmarks in this repository are licensed under [Apache-2.0](LICENSE).
