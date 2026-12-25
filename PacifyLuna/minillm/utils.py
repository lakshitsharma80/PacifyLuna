"""
utils.py
========
Small shared helper functions used by both train.py and inference.py.
Keeping them here (instead of duplicating them in both files) is just
good software hygiene - one place to fix a bug, one place to read the
logic.
"""

from __future__ import annotations
import glob
import os
import random
import time
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int):
    """Seed every source of randomness we use, so a training run (or a
    tokenizer training run) is reproducible given the same data and config.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but no CUDA GPU is available.")
        return torch.device("cuda")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def human_bytes(n: float) -> str:
    """Format a byte count as a human-readable string, e.g. 1536 -> '1.50 KB'."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024.0:
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} PB"


# --------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------
# A checkpoint bundles everything needed to either (a) resume training
# exactly where it left off, or (b) load the model for inference elsewhere:
#   - model weights
#   - optimizer state (needed only to *resume training*, not for inference)
#   - the ModelConfig the weights were created with (so shapes always match)
#   - how many optimization steps and epochs have been completed so far
# --------------------------------------------------------------------------

def save_checkpoint(path: str, model, optimizer, model_cfg, step: int, epoch: int,
                     best_val_loss: float, extra: Optional[dict] = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "model_config": model_cfg.__dict__,
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "timestamp": time.time(),
    }
    if extra:
        payload.update(extra)
    # Save to a temp file then rename: an atomic replace means a crash or
    # interrupted Colab session mid-save can never leave a half-written,
    # corrupted checkpoint file at the real path.
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str, map_location=None) -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def find_latest_checkpoint(out_dir: str) -> Optional[str]:
    """Used for auto-resume: prefer an explicit 'last.pt', else fall back to
    the highest-numbered 'ckpt_step_*.pt' file in out_dir."""
    last_path = os.path.join(out_dir, "last.pt")
    if os.path.exists(last_path):
        return last_path
    candidates = glob.glob(os.path.join(out_dir, "ckpt_step_*.pt"))
    if not candidates:
        return None

    def _step_of(p):
        try:
            return int(os.path.basename(p).split("_")[-1].split(".")[0])
        except ValueError:
            return -1
    return max(candidates, key=_step_of)


def prune_old_checkpoints(out_dir: str, keep_last_n: int):
    """Delete old step-numbered checkpoints beyond keep_last_n, so training
    on Colab's limited disk doesn't fill it up over a long run. 'last.pt' and
    'best.pt' are never pruned."""
    candidates = glob.glob(os.path.join(out_dir, "ckpt_step_*.pt"))

    def _step_of(p):
        try:
            return int(os.path.basename(p).split("_")[-1].split(".")[0])
        except ValueError:
            return -1
    candidates.sort(key=_step_of)
    while len(candidates) > keep_last_n:
        to_remove = candidates.pop(0)
        try:
            os.remove(to_remove)
        except OSError:
            pass


class AverageMeter:
    """Tracks a running average of a scalar (e.g. loss) across many steps."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1):
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.count)
