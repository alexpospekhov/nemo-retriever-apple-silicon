#!/usr/bin/env python3
"""Standalone Apple Neural Engine runner for Nemotron-3-Embed-1B and Nemotron-3.5-Rerank-1B
(Core ML 9 8-bit grouped-channel palettized .mlpackage + zero-copy mmap FP16 token sidecar).
"""
import argparse, time
from pathlib import Path
import numpy as np
import coremltools as ct
from transformers import AutoTokenizer


def load_sidecar(path: Path, vocab_size: int = 131072, hidden_size: int = 2048) -> np.memmap:
    return np.memmap(path, dtype=np.float16, mode="r", shape=(vocab_size, hidden_size))


def encode_inputs(tok, emb_tbl, text: str, seq_len: int = 256, add_special_tokens: bool = True):
    enc = tok(text, padding="max_length", truncation=True, max_length=seq_len, add_special_tokens=add_special_tokens, return_tensors="np")
    ids = enc["input_ids"][0]
    att = enc["attention_mask"][0].astype(np.float32)
    x = np.ascontiguousarray(emb_tbl[ids].astype(np.float32).T[None, :, None, :])
    mask = ((1.0 - att) * -1e4).reshape(1, 1, 1, seq_len).astype(np.float32)
    pool_w = (att / max(float(att.sum()), 1.0)).reshape(1, 1, 1, seq_len).astype(np.float32)
    return x, mask, pool_w


def main():
    p = argparse.ArgumentParser(description="Run Nemotron-3/3.5 1B models on Apple Neural Engine")
    p.add_argument("--model-dir", type=Path, required=True, help="Directory with .mlpackage, sidecar .bin, and tokenizer")
    p.add_argument("--mode", choices=["embed", "rerank"], default="embed")
    p.add_argument("--dim", type=int, default=2048, choices=[2048, 1024, 512, 256, 128], help="Matryoshka output dim")
    p.add_argument("--query", type=str, required=True)
    p.add_argument("--passage", type=str, default=None)
    args = p.parse_args()

    pkgs = list(args.model_dir.glob("*.mlpackage"))
    bins = list(args.model_dir.glob("*.bin"))
    if not pkgs or not bins:
        raise FileNotFoundError(f"Expected .mlpackage and FP16 embedding .bin sidecar in {args.model_dir}")

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    emb_tbl = load_sidecar(bins[0])
    ml = ct.models.MLModel(str(pkgs[0]), compute_units=ct.ComputeUnit.CPU_AND_NE)

    if args.mode == "embed":
        x, mask, pw = encode_inputs(tok, emb_tbl, f"query: {args.query}")
        t0 = time.perf_counter()
        vec = ml.predict({"x": x, "mask": mask, "pool_w": pw})["embedding"].astype(np.float32).ravel()
        ms = (time.perf_counter() - t0) * 1000.0
        vec = vec[: args.dim]
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        print(f"[ANE Embed {args.dim}d] {ms:.2f} ms  norm={np.linalg.norm(vec):.4f}  head={np.round(vec[:6], 4).tolist()}")
        if args.passage:
            xp, mp, pwp = encode_inputs(tok, emb_tbl, f"passage: {args.passage}")
            vp = ml.predict({"x": xp, "mask": mp, "pool_w": pwp})["embedding"].astype(np.float32).ravel()[: args.dim]
            vp = vp / max(float(np.linalg.norm(vp)), 1e-12)
            print(f"[Cosine similarity] {float(np.dot(vec, vp)):.5f}")
    else:
        if not args.passage:
            raise ValueError("--passage is required for --mode rerank")
        pair = f"query: {args.query}\n\npassage: {args.passage}"
        x, mask, pw = encode_inputs(tok, emb_tbl, pair, add_special_tokens=False)
        t0 = time.perf_counter()
        logit = float(np.ravel(ml.predict({"hidden_bc1s": x, "attn_mask": mask, "pool_w": pw})["logit"])[0])
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"[ANE Rerank] {ms:.2f} ms  logit={logit:.5f}")


if __name__ == "__main__":
    main()
