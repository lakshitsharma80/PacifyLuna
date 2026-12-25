"""
config.py
=========
Every "magic number" in MiniLLM lives here, in one place, as a dataclass.

Why a dataclass instead of scattering numbers through the code?
  1. Reproducibility: if you save a ModelConfig alongside a checkpoint, you can
     always reconstruct the exact same architecture later, even if you've
     since changed the defaults below.
  2. Single source of truth: train.py, inference.py and tests all import the
     same config objects, so they can never silently disagree about e.g.
     vocab size or context length.

There are three configs:
  - ModelConfig    : shapes the neural network itself.
  - TrainingConfig : controls the optimization process (lr, batch size, ...).
  - TokenizerConfig: controls the BPE tokenizer (vocab size, special tokens).

None of these classes contain any logic - they are pure data. Keeping data
and logic separate makes both easier to read and to unit test.
"""

from dataclasses import dataclass, field, asdict
import json
import os


@dataclass
class ModelConfig:
    # --- Vocabulary / sequence shape -----------------------------------
    vocab_size: int = 8000        # size of the BPE vocabulary (~8k, per spec)
    context_length: int = 256     # max tokens of context the model can see (block_size)

    # --- Transformer shape -----------------------------------------------
    n_layer: int = 8              # number of decoder blocks stacked on top of each other
    n_head: int = 8               # number of attention heads per block
    n_embd: int = 320             # embedding / hidden dimension ("d_model")
    # Feed-forward inner dimension. The original Transformer paper uses 4x
    # the embedding dimension, which is a good general-purpose default.
    ff_mult: int = 4

    # --- Regularization ---------------------------------------------------
    dropout: float = 0.1          # dropout probability used throughout the network
    bias: bool = True             # whether Linear/LayerNorm layers carry a bias term

    @property
    def ff_dim(self) -> int:
        return self.n_embd * self.ff_mult

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        return self.n_embd // self.n_head

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ModelConfig":
        with open(path) as f:
            data = json.load(f)
        # Only keep keys that are actually fields of ModelConfig, so that old
        # checkpoints trained before a new field was added still load fine.
        valid_keys = {k for k in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid_keys})


@dataclass
class TokenizerConfig:
    vocab_size: int = 8000
    # Special tokens. Every MiniLLM tokenizer reserves these IDs first
    # (0, 1, 2, 3, ...) before any byte-pair-encoded tokens are assigned,
    # so their IDs never shift even if the trained vocabulary changes.
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    bos_token: str = "<bos>"        # beginning of a whole sequence
    eos_token: str = "<eos>"        # end of a whole sequence
    user_token: str = "<user>"      # marks the start of a user turn
    bot_token: str = "<bot>"        # marks the start of an assistant turn
    eot_token: str = "<eot>"        # end of a single conversational turn

    @property
    def special_tokens(self):
        return [
            self.pad_token, self.unk_token, self.bos_token, self.eos_token,
            self.user_token, self.bot_token, self.eot_token,
        ]


@dataclass
class TrainingConfig:
    # --- Data -------------------------------------------------------------
    train_path: str = "data/train.jsonl"
    val_path: str = "data/val.jsonl"
    data_format: str = "auto"      # "jsonl" | "text" | "auto" (detect from extension)
    val_fraction: float = 0.1      # used only if no explicit val_path exists

    # --- Optimization -------------------------------------------------------
    batch_size: int = 32
    grad_accum_steps: int = 1      # simulate a larger batch size without more memory
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0         # max gradient norm (0 disables clipping)

    # --- Schedule -----------------------------------------------------------
    max_epochs: int = 10
    warmup_steps: int = 100
    lr_schedule: str = "cosine"    # "cosine" | "constant"

    # --- Logging / checkpointing --------------------------------------------
    out_dir: str = "checkpoints"
    eval_interval: int = 200       # steps between validation runs
    eval_iters: int = 50           # batches sampled per validation run
    log_interval: int = 20         # steps between console log lines
    save_interval: int = 200       # steps between checkpoint saves
    keep_last_n_checkpoints: int = 3

    # --- Misc ---------------------------------------------------------------
    seed: int = 1337
    device: str = "auto"           # "auto" | "cpu" | "cuda"
    compile_model: bool = False    # torch.compile (only helps on modern GPUs)
    resume: bool = True            # auto-resume from out_dir/last.pt if present


if __name__ == "__main__":
    # Quick sanity check: print the derived shapes and a rough parameter
    # estimate so you can eyeball whether a config change will blow past
    # the ~15M parameter budget before you actually build the model.
    cfg = ModelConfig()
    emb = cfg.vocab_size * cfg.n_embd
    pos = cfg.context_length * cfg.n_embd
    per_layer = 4 * cfg.n_embd ** 2 + 2 * cfg.n_embd * cfg.ff_dim
    layers = per_layer * cfg.n_layer
    head = cfg.vocab_size * cfg.n_embd  # untied output head
    total = emb + pos + layers + head
    print(f"n_embd={cfg.n_embd} n_layer={cfg.n_layer} n_head={cfg.n_head} "
          f"head_dim={cfg.head_dim} ff_dim={cfg.ff_dim}")
    print(f"Rough parameter estimate (excludes biases/LayerNorm, ~1% error): "
          f"{total:,} (~{total/1e6:.2f}M)")
