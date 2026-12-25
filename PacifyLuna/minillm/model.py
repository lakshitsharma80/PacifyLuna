"""
model.py
========
The full MiniLLM architecture: a decoder-only Transformer, the same family
of architecture that powers GPT-style models, just much smaller.

--------------------------------------------------------------------------
ARCHITECTURE OVERVIEW
--------------------------------------------------------------------------
    token ids  --[token embedding]--> vectors  --[+ position embedding]-->
        --[ N x TransformerBlock ]--> --[ final LayerNorm ]-->
        --[ output head (Linear) ]--> logits over vocabulary

Each TransformerBlock is:
    x = x + CausalSelfAttention(LayerNorm(x))      # "pre-norm" residual
    x = x + FeedForward(LayerNorm(x))               # "pre-norm" residual

WHY EMBEDDINGS?
A token ID like 1543 is just an arbitrary index - it carries no information
about meaning on its own. The token embedding table is a learned lookup
table, one row (a vector of size n_embd) per vocabulary entry. Through
training, the model arranges these rows so that tokens used in similar
contexts end up with similar vectors - this is what lets the network reason
about meaning using ordinary vector arithmetic (dot products, sums, etc).

WHY POSITIONAL EMBEDDINGS?
Attention (see attention.py) treats its input as a *set* - if you permuted
the input tokens, plain attention would produce a permuted output but
wouldn't notice anything had changed, because there's nothing in the
attention operation itself that is aware of order. But language is
inherently ordered ("dog bites man" != "man bites dog"). We fix this by
adding a learned vector to each token's embedding that is a function only of
its *position* in the sequence (0, 1, 2, ...), giving the model a way to
tell positions apart. We use *learned* positional embeddings (a simple
lookup table of size context_length, same idea as the token embedding
table) rather than the fixed sinusoidal embeddings of the original "Attention
Is All You Need" paper, because learned embeddings are simpler to implement
correctly and work well at this model scale.

WHY RESIDUAL CONNECTIONS (the "x = x + ...")?
Stacking many layers naively makes gradients hard to propagate back through
the whole network during training (vanishing gradients) - by the time a
gradient signal reaches an early layer, having been multiplied through many
transformations, it can shrink to near zero. A residual/skip connection adds
the *input* of a sublayer directly to its *output*, giving gradients a
direct, untransformed path all the way back through the network ("gradient
highway"). This is one of the key ideas that makes training deep networks
practical at all.

WHY LAYER NORMALIZATION?
LayerNorm rescales each token's vector (across its n_embd dimensions) to
have zero mean and unit variance, then applies a learned scale and shift.
This keeps activations in a numerically well-behaved range as they flow
through many stacked layers, which in practice makes training much more
stable and lets us use larger learning rates. We use "pre-norm" (normalize
*before* each sublayer, not after) because it is known to train more stably
for deep Transformers than the original "post-norm" design.

WHY NEXT-TOKEN PREDICTION?
MiniLLM is trained to solve one simple task repeatedly: "given tokens
0..i, predict token i+1". The output head turns the final hidden vector at
each position into a score ("logit") for every possible next token in the
vocabulary; softmax over those logits gives a probability distribution we
can sample from. Despite being conceptually simple, repeating this one task
over diverse conversational text is what teaches the model grammar, facts,
and conversational structure - it has to learn all of that implicitly in
order to get good at predicting what comes next.
--------------------------------------------------------------------------
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .attention import CausalSelfAttention


class FeedForward(nn.Module):
    """The position-wise feed-forward network inside each Transformer block.

    Applied independently to every token position (no mixing across
    positions happens here - that's attention's job). Structurally it is
    just a 2-layer MLP that expands to a wider hidden dimension (ff_dim,
    typically 4x n_embd) and back down, with a GELU nonlinearity in between.
    Intuitively: attention decides *which* tokens to gather information
    from, and this feed-forward network is where most of the actual
    "thinking"/computation on that gathered information happens.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc_in = nn.Linear(cfg.n_embd, cfg.ff_dim, bias=cfg.bias)
        self.activation = nn.GELU()
        self.fc_out = nn.Linear(cfg.ff_dim, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_in(x)
        x = self.activation(x)
        x = self.fc_out(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """One decoder block: pre-norm self-attention + pre-norm feed-forward,
    each wrapped in a residual connection."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.ff = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.ff(self.ln_2(x))
        return x


class MiniLLM(nn.Module):
    """The complete decoder-only Transformer language model."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.context_length, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        # GPT-2-style scaled initialization for residual projections: because
        # every block *adds* its output to the running residual stream, the
        # variance of activations would otherwise grow with depth (n_layer
        # independent additions). Scaling these specific weights down by
        # 1/sqrt(2 * n_layer) keeps the residual stream's variance roughly
        # constant regardless of how many blocks are stacked.
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        # All weights are initialized randomly from scratch - no pretrained
        # weights of any kind are loaded anywhere in this project. We use
        # the standard GPT-2 initialization scheme: small-std normal for
        # Linear/Embedding weights, zero for biases, and LayerNorm starts
        # as the identity transform (weight=1, bias=0).
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.position_embedding.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """
        idx:     (B, T) tensor of input token ids
        targets: optional (B, T) tensor of "correct next token" ids, shifted
                 by one position relative to idx (see dataset.py). When
                 provided, we also compute and return the cross-entropy loss.
        """
        B, T = idx.shape
        assert T <= self.cfg.context_length, (
            f"sequence length {T} exceeds model's context_length "
            f"{self.cfg.context_length}"
        )

        positions = torch.arange(0, T, dtype=torch.long, device=idx.device)
        # .float() is a no-op when the embedding tables are already float32
        # (the normal case), but is what makes inference still work after
        # quantize.py casts these two tables to float16 to save memory - the
        # rest of the network (including the int8-quantized Linear layers)
        # expects float32 activations.
        tok_emb = self.token_embedding(idx).float()      # (B, T, C)
        pos_emb = self.position_embedding(positions).float()  # (T, C), broadcasts over batch
        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy between predicted next-token distribution and
            # the actual next token, averaged over every position in every
            # sequence in the batch. ignore_index lets us mask out padding
            # positions (see dataset.py, which uses -100 for those).
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int = None, eos_token_id: int = None):
        """Autoregressive generation: repeatedly predict one new token,
        append it, and feed the extended sequence back in. See
        inference.py for the user-facing chat loop built on top of this.
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.cfg.context_length else idx[:, -self.cfg.context_length:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)  # only need next-token logits

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)

            if eos_token_id is not None and (next_id == eos_token_id).all():
                break
        return idx
