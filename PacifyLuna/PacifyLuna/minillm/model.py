"""MiniLLM decoder-only Transformer architecture.

Fixes & upgrades from original repo:
- Conditional embedding cast: only upcasts float16 embeddings to float32 on CPU
  (for post-quantization INT8 inference), preserving full FP16/BF16 AMP speed
  on Google Colab T4 GPUs.
- Added top-p (nucleus sampling) and repetition_penalty to generate(),
  directly implementing the decoding advice from GitHub Discussion #216652.
- Added optional weight tying (cfg.tie_weights).
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CausalSelfAttention
from .config import ModelConfig


class FeedForward(nn.Module):
    """Two-layer GELU MLP."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(cfg.n_embd, cfg.ff_dim, bias=cfg.bias)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(cfg.ff_dim, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc_out(self.act(self.fc_in(x))))


class TransformerBlock(nn.Module):
    """Pre-norm decoder Transformer block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.ff = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.ff(self.ln_2(x))
        return x


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Apply HF-style repetition penalty in-place-safe fashion per batch row."""
    if penalty == 1.0 or token_ids.numel() == 0:
        return logits
    out = logits.clone()
    for b in range(out.size(0)):
        seen = torch.unique(token_ids[b])
        scores = out[b, seen]
        out[b, seen] = torch.where(scores < 0, scores * penalty, scores / penalty)
    return out


def top_k_top_p_filter(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Filter logits using top-k and/or nucleus (top-p) sampling."""
    out = logits
    if top_k is not None and top_k > 0:
        k = min(int(top_k), out.size(-1))
        kth_vals = torch.topk(out, k, dim=-1).values[:, -1:]
        out = out.masked_fill(out < kth_vals, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(out, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)

        # Remove tokens with cumulative probability above threshold,
        # always keeping at least the highest-probability token.
        sorted_remove = cum_probs > top_p
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False

        remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
        out = out.masked_fill(remove_mask, float("-inf"))
    return out


class MiniLLM(nn.Module):
    """Lightweight GPT-style decoder-only Transformer trained from scratch."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.context_length, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        # GPT-2 residual projection scaling
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = idx.size()
        if T > self.cfg.context_length:
            raise ValueError(
                f"Sequence length {T} exceeds context_length {self.cfg.context_length}"
            )

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(pos)

        # Compatibility for INT8 quantized CPU models where embeddings are stored in FP16
        if tok_emb.device.type == "cpu" and tok_emb.dtype == torch.float16:
            tok_emb = tok_emb.float()
            pos_emb = pos_emb.float()

        x = self.drop(tok_emb + pos_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_id: Optional[int] = None,
        stop_token_ids: Optional[Iterable[int]] = None,
    ) -> torch.Tensor:
        """Autoregressively sample tokens with temperature, top-k, top-p, and repetition penalty."""
        stop_set: Set[int] = set(stop_token_ids or [])
        if eos_token_id is not None:
            stop_set.add(int(eos_token_id))

        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.context_length :]
                logits, _ = self(idx_cond)
                next_logits = logits[:, -1, :]

                if repetition_penalty is not None and repetition_penalty != 1.0:
                    next_logits = apply_repetition_penalty(
                        next_logits, idx_cond, float(repetition_penalty)
                    )

                if temperature is None or temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / float(temperature)
                    filtered = top_k_top_p_filter(scaled, top_k=top_k, top_p=top_p)
                    probs = F.softmax(filtered, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                idx = torch.cat((idx, next_token), dim=1)
                if stop_set and idx.size(0) == 1 and int(next_token.item()) in stop_set:
                    break
        finally:
            if was_training:
                self.train()
        return idx
