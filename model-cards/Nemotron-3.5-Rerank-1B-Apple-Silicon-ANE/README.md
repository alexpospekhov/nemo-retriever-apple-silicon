---
license: other
license_name: openmdw-1.1
license_link: https://openmdw.ai/license/1-1/
base_model: nvidia/Nemotron-3.5-Rerank-1B-BF16
base_model_relation: quantized
pipeline_tag: text-ranking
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
  - reranker
  - cross-encoder
  - rag
thumbnail: https://huggingface.co/alexpospekhov/Nemotron-3.5-Rerank-1B-Apple-Silicon-ANE/resolve/main/assets/thumbnail.png
---

# Nemotron-3.5-Rerank-1B on Apple Neural Engine

<p align="center">
  <a href="https://github.com/alexpospekhov/nemo-retriever-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-nemotron-retriever-on-apple-neural-engine-6b1e413f1c25be2686605b4d">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16">Base Model</a> |
  <a href="https://huggingface.co/papers/2612.02850">Paper (arXiv:2612.02850)</a>
</p>

Native Apple Neural Engine conversions of the text cross-encoder from [nvidia/Nemotron-3.5-Rerank-1B-BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16), combining the 16-layer Ministral3 backbone and linear relevance head score.weight. Both builds run 100% on the 16-core Apple Neural Engine with 0% Metal GPU usage. The Core ML 9 8-bit palettized build cuts body weight size from 1,748.3 MB to 878.6 MB and runs at 47.2 ms median latency while preserving 0.999986 cosine parity with FP32 across 48 pairs.

<img class="block dark:hidden" src="./assets/chart-rerank-ane-light.svg" alt="Nemotron-3.5-Rerank-1B M3 Max ANE latency, 48-pair cosine parity, and footprint" />
<img class="hidden dark:block" src="./assets/chart-rerank-ane-dark.svg" alt="Nemotron-3.5-Rerank-1B M3 Max ANE latency, 48-pair cosine parity, and footprint" />

<img class="block dark:hidden" src="./assets/chart-lut8-split-light.svg" alt="Core ML 9 LUT8 ANE vs Core AI FP16 ANE architectural split" />
<img class="hidden dark:block" src="./assets/chart-lut8-split-dark.svg" alt="Core ML 9 LUT8 ANE vs Core AI FP16 ANE architectural split" />

## What changed during porting

1. Externalized the 131,072 x 2,048 token embedding table into a 536.9 MB (536.9 MB (512 MiB)) zero-copy memory-mapped FP16 binary sidecar to avoid large ANE gather ops.
2. Authored all 16 transformer layers in ANE-native BC1S 1x1 convolution layout with precomputed RoPE tables and static sequence length 256.
3. Applied 8-bit grouped-channel k-means palettization with group size 32 via Core ML 9, verified as 909 ANE ops, 0 GPU ops, and 0 CPU ops via MLComputePlan.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (48 GB unified memory, macOS 27.3 RC), with FP64 cosine and SNR measured across 48 deterministic query-passage pairs against PyTorch FP32.

| Variant | Body size (MB) | Standalone (ms) | FP64 cosine | SNR (dB) |
| --- | ---: | ---: | ---: | ---: |
| Core ML 9 ANE LUT8 | 878.6 | 47.22 | 0.999986 | 36.86 |
| Core AI ANE FP16 | 1,748.3 | 104.20 | 0.999995 | 50.10 |

Core ML 9 LUT8 ANE cuts transformer body size by 1.99x to 878.6 MB (1.42 GB for the LUT8 body plus the 536.9 MB (536.9 MB (512 MiB)) mmap token sidecar; this repo also includes the 1,748.3 MB Core AI FP16 build). Standalone median latency drops 2.21x from 104.20 ms to 47.22 ms (p10 46.98 ms), and across 48 live pairs it runs 1.74x faster at 50.65 ms/pair vs 88.04 ms/pair for Core AI FP16 ANE. Paired with Nemotron-3-Embed-1B LUT8, both compiled ANE bodies occupy 1.76 GB on disk (2.83 GB combined with both 536.9 MB (536.9 MB (512 MiB)) token sidecars) on 100% ANE.

## Quickstart

```zsh
hf download alexpospekhov/Nemotron-3.5-Rerank-1B-Apple-Silicon-ANE --local-dir ./Nemotron-3.5-Rerank-1B-Apple-Silicon-ANE
cd ./Nemotron-3.5-Rerank-1B-Apple-Silicon-ANE
shasum -a 256 -c SHA256SUMS
```

```python
import coremltools as ct
import numpy as np

model = ct.models.MLModel(
    "nemotron35_rerank_1b_s256_lut8_g32_ane.mlpackage",
    compute_units=ct.ComputeUnit.CPU_AND_NE,
)
x_bc1s = np.zeros((1, 2048, 1, 256), dtype=np.float32)
attn_mask = np.zeros((1, 1, 1, 256), dtype=np.float32)
pool_w = np.full((1, 1, 1, 256), 1.0 / 256.0, dtype=np.float32)
out = model.predict({"hidden_bc1s": x_bc1s, "attn_mask": attn_mask, "pool_w": pool_w})
logit = float(np.ravel(out["logit"])[0])
print("Relevance logit:", logit)
```

Format pairs as `query: {q}\n\npassage: {d}` with `add_special_tokens=False` to match upstream chat_template.jinja. Core ML 9 LUT8 runs on macOS 15+; the included Core AI `.h15c.aimodelc` bundle targets M3 Max (h15c, macOS 27.3+, `USE_OS_COREAI=1`). End-to-end tokenizer and mmap scripts live in [nemo-retriever-apple-silicon](https://github.com/alexpospekhov/nemo-retriever-apple-silicon).

## Limitations and what failed

- Passing default add_special_tokens=True (injecting BOS/EOS) or the older v1 question/passage separator silently collapses relevance logits without raising an error.
- Static sequence bucket is pinned to 256 tokens; longer documents require chunking or a separate 512-token AOT export.
- This package exports the text cross-encoder branch (language_model plus score.weight). Multimodal image reranking requires matching Rerank-1B vision weights (not interchangeable with the Embed-1B vision tower without weight verification).
- Ships compiled Core ML and Core AI packages, raw FP16 embedding sidecar, and tokenizer JSON only; zero pickle files.

## Credits and license

Original model and weights by NVIDIA Corporation ([nvidia/Nemotron-3.5-Rerank-1B-BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)), derived from mistralai/Ministral-3-3B-Instruct-2512-BF16 and licensed under [OpenMDW-1.1](https://openmdw.ai/license/1-1/).

```bibtex
@misc{nvidia2026nemotron35rerank,
  title  = {Nemotron-3.5-Rerank-1B: Multimodal and multilingual cross-encoder reranker},
  author = {NVIDIA Nemotron Retriever Team},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16}
}
```
