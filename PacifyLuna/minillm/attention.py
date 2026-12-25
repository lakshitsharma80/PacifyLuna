"""
attention.py
============
Multi-head causal self-attention - the mechanism that lets the model decide,
for every token, how much to "pay attention to" every earlier token when
deciding what comes next.

--------------------------------------------------------------------------
THE MATH, EXPLAINED
--------------------------------------------------------------------------
For a sequence of T tokens, each represented as a vector of size n_embd, we
compute three different "views" of every token, using three learned linear
projections:

    Q = X @ W_q      (the "query": what is this token looking for?)
    K = X @ W_k      (the "key": what does this token offer, to be matched against?)
    V = X @ W_v      (the "value": what information does this token actually carry?)

Attention scores between token i and token j are the dot product of i's
query with j's key:

    scores[i, j] = Q[i] . K[j] / sqrt(head_dim)

The division by sqrt(head_dim) ("scaled" dot-product attention) stops the
dot products from growing large in magnitude as head_dim grows, which would
otherwise push the softmax below into a near one-hot (vanishing-gradient)
regime. We then turn scores into probabilities with softmax, so each row
sums to 1 and can be read as "how much of my output comes from each other
token":

    attn[i, :] = softmax(scores[i, :])

Finally, each token's output is a weighted sum of every value vector,
weighted by how much attention it pays to each:

    out[i] = sum_j attn[i, j] * V[j]

CAUSALITY (the "causal" in causal self-attention): this is a *decoder*, so
when predicting token i, it must not be allowed to see tokens i+1, i+2, ...
- that would be cheating (and is physically impossible at generation time,
since those tokens don't exist yet). We enforce this with a causal mask: we
set scores[i, j] = -infinity for every j > i, before the softmax, so after
softmax those positions get probability exactly 0.

MULTI-HEAD: instead of doing this once with the full n_embd-sized vectors,
we split Q, K, V into `n_head` smaller chunks ("heads") of size `head_dim =
n_embd / n_head`, run the whole attention computation independently and in
parallel within each head, then concatenate the results back together. This
lets different heads specialize - e.g. one head might learn to track "the
most recent noun", another "the subject of the sentence" - without any one
head's vectors becoming so large that specialization is diluted.
--------------------------------------------------------------------------
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class CausalSelfAttention(nn.Module):
    """One multi-head causal self-attention layer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.n_embd = cfg.n_embd

        # A single Linear layer that produces Q, K and V all at once (3x the
        # width of a normal projection) is mathematically identical to three
        # separate Linear(n_embd, n_embd) layers, but is one matrix multiply
        # instead of three, which is faster on both CPU and GPU.
        self.qkv_proj = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        # Output projection, applied after the heads are concatenated back
        # together, lets the model mix information across heads.
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)

        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Precompute whether we can use PyTorch's fused, memory-efficient
        # attention kernel (much faster, mathematically equivalent). We keep
        # a manual fallback implementation too, both so this still runs on
        # older torch versions and so you can read exactly what the fused
        # kernel is doing under the hood.
        self.use_flash = hasattr(F, "scaled_dot_product_attention")

        # A lower-triangular matrix of 1s is our causal mask template. We
        # register it as a buffer (not a parameter) so it moves with the
        # model between CPU/GPU via .to(device) but is never trained.
        causal_mask = torch.tril(torch.ones(cfg.context_length, cfg.context_length))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, cfg.context_length, cfg.context_length))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, time (sequence length), channels (n_embd)

        qkv = self.qkv_proj(x)                      # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)     # each (B, T, C)

        # Reshape (B, T, C) -> (B, n_head, T, head_dim) so every head's
        # attention is computed independently via batched matrix multiply.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_flash:
            # is_causal=True applies exactly the lower-triangular mask
            # described above, fused efficiently inside one kernel call.
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Manual implementation, spelled out exactly as in the math
            # explanation above - useful for understanding / debugging.
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, n_head, T, head_dim)

        # Concatenate heads back into (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.out_proj(y))
        return y
