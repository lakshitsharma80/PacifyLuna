"""Configuration dataclasses for PacifyLuna / MiniLLM.

Includes defaults tuned for Google Colab T4 GPU (15 GB VRAM) following
community best practices:
- Two-stage pipeline support: 'pretrain' (next-token prediction) -> 'sft'
  (chat/instruction fine-tuning with assistant-only loss masking).
- Early stopping & best-validation checkpointing to avoid 60-epoch overfitting.
- Automatic FP16/BF16 mixed precision (AMP) and gradient accumulation.
- Decoding controls: temperature, top_k, top_p (nucleus), repetition_penalty.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import List, Type, TypeVar

T = TypeVar("T")

DEFAULT_SPECIAL_TOKENS: List[str] = [
    "<pad>",   # 0
    "<unk>",   # 1
    "<bos>",   # 2
    "<eos>",   # 3
    "<user>",  # 4
    "<bot>",   # 5
    "<eot>",   # 6
]


def _load_dataclass(cls: Type[T], path: str | Path) -> T:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    valid = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in raw.items() if k in valid}
    return cls(**filtered)


@dataclass
class ModelConfig:
    """Architecture hyperparameters for MiniLLM (~15M params by default)."""

    vocab_size: int = 8000
    context_length: int = 256
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 320
    ff_mult: int = 4
    dropout: float = 0.1
    bias: bool = True
    tie_weights: bool = False

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.context_length < 16:
            raise ValueError("context_length must be >= 16")
        if self.vocab_size < 263:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be >= 263 (7 special + 256 bytes)"
            )

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def ff_dim(self) -> int:
        return self.n_embd * self.ff_mult

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return _load_dataclass(cls, path)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TokenizerConfig:
    """Byte-level BPE tokenizer settings."""

    vocab_size: int = 8000
    special_tokens: List[str] = field(
        default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS)
    )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TokenizerConfig":
        return _load_dataclass(cls, path)


@dataclass
class TrainingConfig:
    """Training loop hyperparameters optimized for Colab T4 GPU."""

    # Data
    train_path: str = "data/large_dataset/train.jsonl"
    val_path: str = "data/large_dataset/val.jsonl"
    data_format: str = "auto"  # "auto" | "chat" | "text"
    val_fraction: float = 0.05
    deduplicate: bool = True

    # Stage: "pretrain" (loss on all tokens) or "sft" (loss on <bot>..<eot> only)
    mode: str = "sft"

    # Optimization (T4-friendly defaults)
    batch_size: int = 32
    grad_accum_steps: int = 2  # effective batch = 64 sequences
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    max_epochs: int = 5
    max_steps: int = 0  # 0 = run until max_epochs or early stopping
    warmup_steps: int = 100
    lr_schedule: str = "cosine"  # "cosine" | "constant"

    # Overfitting prevention (Discussion #216652)
    patience: int = 5  # eval checks with no val_loss improvement before stop (0=off)
    min_delta: float = 0.002  # minimum val_loss improvement to reset patience

    # Pipeline sanity check (kr1shhna's 20-conversation memorization test)
    overfit_test: int = 0  # >0 keeps only first N conversations & trains to overfit

    # Precision & performance
    device: str = "auto"
    amp: str = "auto"  # "auto" | "fp16" | "bf16" | "none"
    compile_model: bool = False
    num_workers: int = 0

    # Checkpointing & logging (frequent saves for Colab disconnects)
    out_dir: str = "checkpoints"
    tokenizer_path: str = ""  # empty = out_dir/tokenizer.json
    init_from: str = ""  # optional pretrained best.pt for Stage-2 SFT
    eval_interval: int = 100
    eval_iters: int = 40
    log_interval: int = 20
    save_interval: int = 100
    keep_last_n_checkpoints: int = 3
    resume: bool = True
    seed: int = 1337
    plot_path: str = ""  # empty = out_dir/loss_curve.png

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


@dataclass
class GenerationConfig:
    """Sampling controls for chat & evaluation (Discussion #216652)."""

    max_new_tokens: int = 160
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.15
