---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/Nemotron-3-Embed-1B-BF16
base_model_relation: quantized
pipeline_tag: feature-extraction
library_name: coreml
language:
  - multilingual
tags:
  - coreml
  - coreai
  - aimodel
  - apple-silicon
  - ane
  - on-device
  - text-embeddings
  - matryoshka
  - rag
thumbnail: https://huggingface.co/alexpospekhov/Nemotron-3-Embed-1B-Apple-Silicon-ANE/resolve/main/assets/thumbnail.png
---

# Nemotron-3-Embed-1B on Apple Neural Engine

<p align="center">
  <a href="https://github.com/alexpospekhov/nemo-retriever-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-nemotron-retriever-on-apple-neural-engine-6b1e413f1c25be2686605b4d">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16">Base Model</a> |
  <a href="https://huggingface.co/papers/2612.02850">Paper (arXiv:2612.02850)</a>
</p>

Native Apple Neural Engine conversions of [nvidia/Nemotron-3-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16), a 1.14B parameter 16-layer Ministral3 dense retriever. Both included builds run 100% on the 16-core Apple Neural Engine with 0% Metal GPU usage, keeping the GPU idle for local LLM decoding. Core ML 9 8-bit grouped-channel palettization halves body weight size from 1,748.3 MB to 878.6 MB and runs at 47.2 ms median latency while preserving 100.0% Recall@1 across Russian, English, and Spanish queries.

<img class="block dark:hidden" src="./assets/chart-lut8-split-light.svg" alt="Core ML 9 LUT8 ANE vs Core AI FP16 ANE architectural split" />
<img class="hidden dark:block" src="./assets/chart-lut8-split-dark.svg" alt="Core ML 9 LUT8 ANE vs Core AI FP16 ANE architectural split" />

## What changed during porting

1. Externalized the 131,072 x 2,048 token embedding table into a 536.9 MB (536.9 MB (512 MiB)) zero-copy memory-mapped FP16 binary sidecar (`nemotron3_embed_tokens_f16.bin`) so the ANE graph avoids large gather operations.
2. Authored all 16 bidirectional Ministral3 blocks in ANE-native BC1S 1x1 convolution layout with static sequence bucket 256 and precomputed RoPE tables.
3. Applied 8-bit grouped-channel k-means palettization with group size 32 via Core ML 9 to halve ANE DRAM traffic on the 1.14B transformer body, verified as 913 ANE ops, 0 GPU ops, and 0 CPU ops via MLComputePlan.

## Measured benchmarks on M3 Max

Recorded synchronously on an Apple M3 Max (48 GB unified memory, macOS 27.3 RC) on a custom 24-query Russian, English, and Spanish technical retrieval suite (RU->EN, EN->RU, EN->EN, ES->EN). Outputs were compared against PyTorch FP32 references with cosine and SNR computed in IEEE-754 double precision (FP64).

| Variant | Body size (MB) | Median (ms) | FP64 cosine | Recall@1 |
| --- | ---: | ---: | ---: | ---: |
| Core ML 9 ANE LUT8 | 878.6 | 47.23 | 0.999083 | 100.0% |
| Core AI ANE FP16 | 1,748.3 | 83.13 | 0.999972 | 100.0% |

Across 48 live corpus calls, Core ML 9 LUT8 ANE reaches 48.85 ms median latency with 47.12 ms p10 standalone and 27.37 dB SNR. It holds 1.0000 NDCG@10 across all four language pairs, running 1.76x faster standalone and 2.03x faster across 48 corpus calls than Core AI FP16 ANE at 99.07 ms corpus median and 42.50 dB SNR. Body sizes above exclude the required 536.9 MB or 536.9 MB (512 MiB) mmap FP16 token sidecar, giving 1.42 GB for the Core ML 9 LUT8 body plus sidecar or 2.29 GB for Core AI FP16 plus sidecar; both variants ship in this repo.

### Matryoshka dimension truncation

Truncating and L2-renormalizing the 2048-dimensional ANE output shrinks vector index storage on the 24-query suite, where 1 query equals 4.2% granularity. On Core AI FP16 ANE, Recall@1 holds at 100.0% for 2048d, 1024d, and 256d in the table below. On Core ML 9 LUT8 ANE at 48.1 ms live capture across 913 ANE ops and 0% GPU, Recall@1 hits 24/24 or 100.0% at 2048d and 23/24 or 95.8% at Matryoshka 256d for an 8x smaller vector database.

<img class="block dark:hidden" src="./assets/demo-nemotron3-lut8-matrix-light.svg" alt="Live Nemotron-3-Embed-1B Core ML 9 LUT8 ANE 24x24 cross-lingual retrieval matrix comparing full 2048d against Matryoshka 256d" />
<img class="hidden dark:block" src="./assets/demo-nemotron3-lut8-matrix-dark.svg" alt="Live Nemotron-3-Embed-1B Core ML 9 LUT8 ANE 24x24 cross-lingual retrieval matrix comparing full 2048d against Matryoshka 256d" />

Core AI FP16 ANE Matryoshka truncation sweep on the same 24-query RU/EN/ES corpus. The Core ML 9 LUT8 matrix above hits 100.0% at 2048d and 95.8% at 256d at 48.1 ms live pass vs 47.2 ms standalone median.

Core AI FP16 ANE Matryoshka truncation sweep on the same 24-query RU/EN/ES corpus (while the Core ML 9 LUT8 matrix above reaches 100.0% at 2048d and 95.8% at 256d; 48.1 ms live matrix pass vs 47.2 ms standalone median):

| Output dims | Index savings | Recall@1 | NDCG@10 |
| ---: | ---: | ---: | ---: |
| 2048 | 1.0x | 100.0% | 1.0000 |
| 1024 | 2.0x | 100.0% | 1.0000 |
| 512 | 4.0x | 95.8% | 0.9846 |
| 256 | 8.0x | 100.0% | 1.0000 |
| 128 | 16.0x | 91.7% | 0.9692 |

## Quickstart

```zsh
hf download alexpospekhov/Nemotron-3-Embed-1B-Apple-Silicon-ANE --local-dir ./Nemotron-3-Embed-1B-Apple-Silicon-ANE
cd ./Nemotron-3-Embed-1B-Apple-Silicon-ANE
shasum -a 256 -c SHA256SUMS
```

```python
import coremltools as ct
import numpy as np

model = ct.models.MLModel(
    "nemotron3_embed_1b_s256_lut8_g32_ane.mlpackage",
    compute_units=ct.ComputeUnit.CPU_AND_NE,
)
x_bc1s = np.zeros((1, 2048, 1, 256), dtype=np.float32)
attn_mask = np.zeros((1, 1, 1, 256), dtype=np.float32)
pool_weights = np.full((1, 1, 1, 256), 1.0 / 256.0, dtype=np.float32)
out = model.predict({"x": x_bc1s, "mask": attn_mask, "pool_w": pool_weights})
vec = out["embedding"].ravel()
print("Embedding shape:", vec.shape)
```

Core ML 9 LUT8 runs on macOS 15+, while the optional Core AI .h15c.aimodelc bundle targets M3 Max h15c on macOS 27.3+ with USE_OS_COREAI=1. Full end-to-end tokenizer and mmap sidecar scripts using nemotron3_embed_tokens_f16.bin live in [nemo-retriever-apple-silicon](https://github.com/alexpospekhov/nemo-retriever-apple-silicon).

## Limitations and what failed

- Core AI weight INT8 quantization and MLIR 8-bit LUT palettization fail offline ANE compilation (`aneCompileStatus=1`) under `coreai-build 3610.5.4`. Use Core ML 9 LUT8 for 1.99x smaller size and 1.76x higher ANE speed, or Core AI FP16 when 0.999972 cosine fidelity is required.
- Sequence length is fixed to 256 tokens; longer passages require chunking or a separate static bucket export.
- Ships compiled Apple Silicon packages, raw FP16 embedding sidecar, and tokenizer JSON only; zero pickle files.

## Credits and license

Original model and trained weights by NVIDIA Corporation ([nvidia/Nemotron-3-Embed-1B-BF16](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16)), derived from `mistralai/Ministral-3-3B-Instruct-2512` and licensed under [OpenMDW-1.1](https://openmdw.ai/license/1-1/).

```bibtex
@misc{nvidia2026nemotron3embed,
  title  = {Nemotron-3-Embed-1B: Multilingual dense text retrieval model},
  author = {NVIDIA Nemotron Retriever Team},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16}
}
```
