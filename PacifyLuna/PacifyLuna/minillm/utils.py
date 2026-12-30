"""Shared utilities: seeding, device/AMP selection, atomic checkpointing, logging."""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(requested: str, device: torch.device) -> Tuple[Optional[torch.dtype], bool]:
    """Return (autocast_dtype, use_grad_scaler) appropriate for the hardware."""
    req = requested.lower()
    if req == "none" or device.type != "cuda":
        return None, False
    if req == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    if req == "fp16":
        return torch.float16, True
    # "auto": BF16 on Ampere+, FP16 on T4/Volta/Pascal
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def human_bytes(num_bytes: float) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} PB"


def save_checkpoint(payload: Dict, path: str | Path) -> Path:
    """Atomically write checkpoint via temp file + os.replace (safe on Colab/Drive)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    return target


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Dict:
    return torch.load(Path(path), map_location=map_location, weights_only=False)


_STEP_RE = re.compile(r"ckpt_step_(\d+)\.pt$")


def find_latest_checkpoint(out_dir: str | Path) -> Optional[Path]:
    """Prefer last.pt, otherwise return the highest-step ckpt_step_N.pt."""
    root = Path(out_dir)
    if not root.exists():
        return None
    last_pt = root / "last.pt"
    if last_pt.exists():
        return last_pt
    candidates: List[Tuple[int, Path]] = []
    for p in root.glob("ckpt_step_*.pt"):
        m = _STEP_RE.search(p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def prune_old_checkpoints(out_dir: str | Path, keep_last_n: int = 3) -> None:
    """Keep only the newest N numbered checkpoints (never touches best.pt or last.pt)."""
    if keep_last_n <= 0:
        return
    root = Path(out_dir)
    if not root.exists():
        return
    numbered: List[Tuple[int, Path]] = []
    for p in root.glob("ckpt_step_*.pt"):
        m = _STEP_RE.search(p.name)
        if m:
            numbered.append((int(m.group(1)), p))
    numbered.sort(key=lambda x: x[0])
    for _, old_path in numbered[:-keep_last_n]:
        try:
            old_path.unlink()
        except OSError:
            pass


class AverageMeter:
    """Running average tracker for losses and throughput."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)
