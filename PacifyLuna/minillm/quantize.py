"""
quantize.py
===========
Post-training dynamic INT8 quantization, plus actual measurement of
resulting file size and runtime RAM usage. The spec is explicit that we
must *measure*, not *assume*, memory behavior - so every number this module
reports comes from actually running the model, not from a theoretical
calculation.

--------------------------------------------------------------------------
WHAT IS QUANTIZATION, AND WHY INT8?
--------------------------------------------------------------------------
By default, PyTorch stores every weight as a 32-bit floating point number
(float32, 4 bytes each). Quantization replaces those with a cheaper
representation - here, 8-bit integers (int8, 1 byte each) - cutting the
storage and memory footprint of quantized layers to roughly 1/4 (plus a
small amount for the per-tensor/per-channel scale factors needed to convert
back to approximate float values at compute time).

We use PyTorch's built-in *dynamic* quantization (`torch.quantization.
quantize_dynamic`), which quantizes the weights of Linear layers ahead of
time, and quantizes activations on-the-fly during inference. This is the
simplest form of quantization to apply correctly and is well suited to a
CPU-bound, memory-constrained deployment target (like a free Colab CPU
runtime or a modest laptop) - exactly the kind of "limited hardware" this
project targets. It does not require a separate calibration dataset (unlike
static quantization), at some cost in precision versus static/QAT methods -
an acceptable trade for a model this size.

Note: dynamic quantization in PyTorch only accelerates/shrinks nn.Linear
(and nn.LSTM) layers. Embedding tables are not quantized by this method, so
for a model with a large vocabulary the embedding + output-head weights
(which dominate parameter count here) remain float32 unless we also apply
`torch.quantization.quantize_dynamic(..., {nn.Embedding})`-style handling,
which we do below using float16 for the embedding tables specifically
(half the size of float32, negligible quality loss, and safe to do on CPU).
--------------------------------------------------------------------------
"""

from __future__ import annotations
import copy
import json
import os
import subprocess
import sys
import time
import warnings
from typing import Tuple

import torch
import torch.nn as nn

# torch's eager-mode dynamic quantization API (used below) is functionally
# correct but prints a deprecation notice pointing at a newer `torchao`
# replacement API. We silence just that notice to keep benchmark output
# readable; it does not affect correctness of the quantized model produced.
warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")
warnings.filterwarnings("ignore", message=".*quantized tensor creation functions.*")

from .model import MiniLLM
from .utils import human_bytes


def quantize_model(model: MiniLLM) -> nn.Module:
    """Return an INT8-quantized copy of `model`, ready for CPU inference.

    - All nn.Linear layers (the large majority of parameters outside the
      embedding tables: every attention projection and every feed-forward
      layer) are dynamically quantized to int8.
    - Embedding tables (token + positional) are cast to float16, which
      halves their size with negligible precision loss, since dynamic
      quantization does not touch Embedding layers.
    """
    model = model.to("cpu").eval()
    quantized = torch.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8,
    )
    quantized.token_embedding = quantized.token_embedding.half()
    quantized.position_embedding = quantized.position_embedding.half()
    return quantized


def save_quantized(model: nn.Module, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)


def measure_file_size(path: str) -> int:
    """Actual size on disk, in bytes."""
    return os.path.getsize(path)


def measure_inference_ram_subprocess(checkpoint_path: str, tokenizer_path: str, mode: str,
                                      sample_text: str = "Hello there",
                                      n_generate: int = 20) -> Tuple[int, float]:
    """Launch a fresh subprocess that loads the model fresh (mode='fp32' or
    'int8') and runs one generation call, then reports that subprocess's own
    peak resident set size (RSS) - i.e. real, physical RAM used by the whole
    process (PyTorch runtime included), not a Python-object-only estimate.
    See _bench_worker.py for why a subprocess is used.
    """
    cmd = [
        sys.executable, "-m", "minillm._bench_worker",
        "--checkpoint", checkpoint_path,
        "--tokenizer", tokenizer_path,
        "--mode", mode,
        "--sample_text", sample_text,
        "--n_generate", str(n_generate),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"Benchmark subprocess failed:\n{proc.stderr}")
    # The worker prints exactly one JSON line; take the last non-empty line
    # in case any library prints warnings to stdout before it.
    last_line = [l for l in proc.stdout.strip().splitlines() if l.strip()][-1]
    data = json.loads(last_line)
    return data["peak_rss_bytes"], data["tokens_per_sec"]


def benchmark(model: MiniLLM, tok, sample_text: str = "Hello there", n_generate: int = 20,
              verbose: bool = True, checkpoint_path: str = None, tokenizer_path: str = None) -> dict:
    """Run the full measurement suite described in the project spec:
    parameter count, float32 vs int8 file size on disk, and actual peak RAM
    used during a real generation call (measured as whole-process RSS in a
    clean subprocess), for both the full-precision and the quantized model.
    Returns a dict of results and prints a human-readable report.

    If checkpoint_path/tokenizer_path are not given, this function writes a
    temporary fp32 checkpoint from `model` itself so the subprocess
    measurement always reflects the exact weights passed in.
    """
    results = {}
    n_params = sum(p.numel() for p in model.parameters())
    results["n_parameters"] = n_params

    tmp_ckpt = checkpoint_path
    cleanup_ckpt = False
    if tmp_ckpt is None:
        from .utils import save_checkpoint
        tmp_ckpt = "/tmp/_minillm_bench_fp32.pt"
        save_checkpoint(tmp_ckpt, model, None, model.cfg, step=0, epoch=0, best_val_loss=0.0)
        cleanup_ckpt = True
    tok_path = tokenizer_path
    cleanup_tok = False
    if tok_path is None:
        tok_path = "/tmp/_minillm_bench_tok.json"
        tok.save(tok_path)
        cleanup_tok = True

    results["fp32_file_bytes"] = measure_file_size(tmp_ckpt)

    q_model = quantize_model(copy.deepcopy(model))
    int8_path = "/tmp/_minillm_int8_bench.pt"
    save_quantized(q_model, int8_path)
    results["int8_file_bytes"] = measure_file_size(int8_path)
    os.remove(int8_path)

    peak_ram_fp32, tps_fp32 = measure_inference_ram_subprocess(
        tmp_ckpt, tok_path, "fp32", sample_text, n_generate)
    results["fp32_inference_peak_rss_bytes"] = peak_ram_fp32
    results["fp32_tokens_per_sec"] = tps_fp32

    peak_ram_int8, tps_int8 = measure_inference_ram_subprocess(
        tmp_ckpt, tok_path, "int8", sample_text, n_generate)
    results["int8_inference_peak_rss_bytes"] = peak_ram_int8
    results["int8_tokens_per_sec"] = tps_int8

    if cleanup_ckpt:
        os.remove(tmp_ckpt)
    if cleanup_tok:
        os.remove(tok_path)

    if verbose:
        print("=" * 64)
        print("MiniLLM benchmark report (measured, not estimated)")
        print("=" * 64)
        print(f"Parameters                 : {n_params:,} ({n_params/1e6:.2f}M)")
        print(f"FP32 checkpoint size        : {human_bytes(results['fp32_file_bytes'])}")
        print(f"INT8 checkpoint size        : {human_bytes(results['int8_file_bytes'])}")
        shrink = results['fp32_file_bytes'] / max(1, results['int8_file_bytes'])
        print(f"  -> shrink factor          : {shrink:.2f}x")
        print(f"FP32 process peak RSS       : {human_bytes(peak_ram_fp32)} "
              f"({tps_fp32:.1f} tok/s)  [fresh subprocess, incl. PyTorch overhead]")
        print(f"INT8 process peak RSS       : {human_bytes(peak_ram_int8)} "
              f"({tps_int8:.1f} tok/s)  [fresh subprocess, incl. PyTorch overhead]")
        two_gb = 2 * 1024 ** 3
        fits_storage = results['int8_file_bytes'] < two_gb
        fits_ram = peak_ram_int8 < two_gb
        print(f"INT8 checkpoint < 2GB on disk?  : {fits_storage}")
        print(f"INT8 whole-process RSS < 2GB?   : {fits_ram}")
        print("=" * 64)
    return results


if __name__ == "__main__":
    import argparse
    from .config import ModelConfig
    from .tokenizer import BPETokenizer
    from .utils import load_checkpoint

    ap = argparse.ArgumentParser(description="Quantize a MiniLLM checkpoint and benchmark it.")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, required=True)
    ap.add_argument("--out", type=str, default="checkpoints/model_int8.pt")
    args = ap.parse_args()

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    cfg = ModelConfig(**ckpt["model_config"])
    model = MiniLLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    tok = BPETokenizer.load(args.tokenizer)

    benchmark(model, tok, checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer)

    q_model = quantize_model(model)
    save_quantized(q_model, args.out)
    print(f"Quantized model saved to {args.out}")
