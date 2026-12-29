"""INT8 dynamic quantization & benchmarking utilities.

CRITICAL BUG FIX (from repo audit):
- Original `save_quantized()` saved a raw `model.state_dict()` with NO
  `model_config` key, causing `inference.py --quantized` to crash with
  `KeyError: 'model_config'`.
- Fixed: `save_quantized()` now saves a structured checkpoint dictionary with
  `model_config`, `model_state_dict`, `is_quantized: True`, and metadata.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import ModelConfig
from .model import MiniLLM
from .utils import human_bytes, load_checkpoint, save_checkpoint


def quantize_model(model: MiniLLM) -> nn.Module:
    """Dynamically quantize nn.Linear layers to INT8 on CPU and cast embeddings to FP16."""
    model_cpu = model.to("cpu").eval()
    q_model = torch.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear},
        dtype=torch.qint8,
    )
    if hasattr(q_model, "token_embedding"):
        q_model.token_embedding.half()
    if hasattr(q_model, "position_embedding"):
        q_model.position_embedding.half()
    return q_model


def save_quantized(
    q_model: nn.Module,
    model_cfg: ModelConfig,
    path: str | Path,
) -> Path:
    """Save a quantized model WITH its ModelConfig and is_quantized=True flag."""
    payload = {
        "model_config": model_cfg.to_dict(),
        "model_state_dict": q_model.state_dict(),
        "is_quantized": True,
    }
    return save_checkpoint(payload, path)


def load_quantized_model(path: str | Path) -> tuple[nn.Module, ModelConfig]:
    """Load either a wrapped quantized checkpoint OR a raw FP32 checkpoint into INT8."""
    ckpt = load_checkpoint(path, map_location="cpu")
    if "model_config" not in ckpt:
        raise KeyError(
            f"Checkpoint {path} is missing 'model_config'. Re-export it with "
            "`python -m minillm.quantize --checkpoint <fp32_ckpt> --out <int8_ckpt>`."
        )
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    base = MiniLLM(cfg).cpu().eval()
    if ckpt.get("is_quantized", False):
        q_model = quantize_model(base)
        q_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        return q_model, cfg
    base.load_state_dict(ckpt["model_state_dict"], strict=True)
    return quantize_model(base), cfg


def measure_file_size(path: str | Path) -> int:
    return Path(path).stat().st_size


def measure_inference_ram_subprocess(
    ckpt_path: str | Path,
    quantized: bool = False,
    prompt_len: int = 16,
    max_new_tokens: int = 64,
) -> Dict:
    """Run inference in a fresh subprocess so peak RSS is uncontaminated."""
    cmd = [
        sys.executable,
        "-m",
        "minillm._bench_worker",
        "--checkpoint",
        str(ckpt_path),
        "--prompt_len",
        str(prompt_len),
        "--max_new_tokens",
        str(max_new_tokens),
    ]
    if quantized:
        cmd.append("--quantized")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def benchmark(
    fp32_checkpoint: str | Path,
    out_quantized: Optional[str | Path] = None,
    max_new_tokens: int = 64,
) -> Dict:
    """Quantize checkpoint and compare FP32 vs INT8 size, peak RSS, and tok/s."""
    ckpt_p = Path(fp32_checkpoint)
    ckpt = load_checkpoint(ckpt_p, map_location="cpu")
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MiniLLM(cfg).cpu().eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    q_model = quantize_model(model)

    tmp_dir_ctx = None
    if out_quantized is None:
        tmp_dir_ctx = tempfile.TemporaryDirectory()
        q_path = Path(tmp_dir_ctx.name) / "model_int8.pt"
    else:
        q_path = Path(out_quantized)

    try:
        save_quantized(q_model, cfg, q_path)
        fp32_bytes = measure_file_size(ckpt_p)
        int8_bytes = measure_file_size(q_path)
        fp32_stats = measure_inference_ram_subprocess(ckpt_p, quantized=False, max_new_tokens=max_new_tokens)
        int8_stats = measure_inference_ram_subprocess(q_path, quantized=True, max_new_tokens=max_new_tokens)
        return {
            "fp32_size_bytes": fp32_bytes,
            "int8_size_bytes": int8_bytes,
            "compression_ratio": round(fp32_bytes / max(int8_bytes, 1), 2),
            "fp32_peak_rss_bytes": fp32_stats["peak_rss_bytes"],
            "int8_peak_rss_bytes": int8_stats["peak_rss_bytes"],
            "fp32_tokens_per_sec": fp32_stats["tokens_per_sec"],
            "int8_tokens_per_sec": int8_stats["tokens_per_sec"],
            "quantized_path": str(q_path) if out_quantized else None,
        }
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()


def main() -> None:
    p = argparse.ArgumentParser(description="Quantize and benchmark a PacifyLuna checkpoint")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--out", default="checkpoints/model_int8.pt")
    p.add_argument("--max_new_tokens", type=int, default=64)
    args = p.parse_args()

    res = benchmark(args.checkpoint, out_quantized=args.out, max_new_tokens=args.max_new_tokens)
    print(f"FP32 size:   {human_bytes(res['fp32_size_bytes'])} | {res['fp32_tokens_per_sec']:.1f} tok/s | RSS {human_bytes(res['fp32_peak_rss_bytes'])}")
    print(f"INT8 size:   {human_bytes(res['int8_size_bytes'])} | {res['int8_tokens_per_sec']:.1f} tok/s | RSS {human_bytes(res['int8_peak_rss_bytes'])}")
    print(f"Compression: {res['compression_ratio']}x smaller -> saved to {res['quantized_path']}")


if __name__ == "__main__":
    main()
