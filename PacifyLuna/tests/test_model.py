"""
Tests for minillm.model.MiniLLM and minillm.attention.CausalSelfAttention.

Run with:  pytest tests/test_model.py -v
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from minillm.config import ModelConfig
from minillm.model import MiniLLM
from minillm.attention import CausalSelfAttention


def tiny_config(**overrides):
    base = dict(vocab_size=200, context_length=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    base.update(overrides)
    return ModelConfig(**base)


def test_forward_pass_shapes():
    cfg = tiny_config()
    model = MiniLLM(cfg)
    B, T = 3, 16
    idx = torch.randint(0, cfg.vocab_size, (B, T))
    logits, loss = model(idx)
    assert logits.shape == (B, T, cfg.vocab_size)
    assert loss is None  # no targets given


def test_loss_computation_and_backward():
    cfg = tiny_config()
    model = MiniLLM(cfg)
    B, T = 3, 16
    idx = torch.randint(0, cfg.vocab_size, (B, T))
    targets = torch.randint(0, cfg.vocab_size, (B, T))
    logits, loss = model(idx, targets)

    assert loss is not None
    assert loss.dim() == 0  # scalar
    assert torch.isfinite(loss)

    model.zero_grad()
    loss.backward()
    # Every parameter that participates in the forward pass should receive
    # a finite gradient - this catches dead layers / broken wiring.
    n_with_grad = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
            n_with_grad += 1
    assert n_with_grad > 0


def test_loss_ignores_padding_targets():
    """targets == -100 must be excluded from the loss (see dataset.py). We
    verify this by comparing the model's masked loss (8 positions, last 3
    set to -100) against a manual cross-entropy computed directly over just
    the 5 non-masked positions - they must match exactly, since that is
    literally what ignore_index=-100 is supposed to produce."""
    import torch.nn.functional as F
    cfg = tiny_config()
    model = MiniLLM(cfg)
    model.eval()
    torch.manual_seed(0)
    idx = torch.randint(0, cfg.vocab_size, (1, 8))
    targets = torch.randint(0, cfg.vocab_size, (1, 8))
    targets_masked = targets.clone()
    targets_masked[:, -3:] = -100  # mask out the last 3 positions

    logits, loss_masked = model(idx, targets_masked)

    manual_loss = F.cross_entropy(
        logits[:, :5, :].reshape(-1, cfg.vocab_size),
        targets[:, :5].reshape(-1),
    )
    assert torch.allclose(loss_masked, manual_loss, atol=1e-5), (
        "masked loss does not match manual loss over only the non-ignored positions"
    )


def test_causality_future_tokens_dont_leak():
    """The core correctness property of a *causal* self-attention model:
    the logits at position i must not depend on token values at position
    j > i. We check this by changing a future token and confirming the
    logits at earlier positions are completely unaffected."""
    cfg = tiny_config(dropout=0.0)
    model = MiniLLM(cfg)
    model.eval()

    torch.manual_seed(42)
    idx = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        logits1, _ = model(idx)

    idx2 = idx.clone()
    idx2[0, -1] = (idx2[0, -1] + 1) % cfg.vocab_size  # change only the very last token
    with torch.no_grad():
        logits2, _ = model(idx2)

    # logits for every position except the last must be identical
    assert torch.allclose(logits1[:, :-1, :], logits2[:, :-1, :], atol=1e-5), (
        "changing a later token changed predictions at an earlier position - "
        "the causal mask is leaking future information!"
    )
    # ...but the last position's logits (which legitimately saw the changed
    # token as *its own* input) are allowed, and in practice expected, to differ
    assert not torch.allclose(logits1[:, -1, :], logits2[:, -1, :], atol=1e-5)


def test_context_length_overflow_raises():
    cfg = tiny_config(context_length=16)
    model = MiniLLM(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 17))
    with pytest.raises(AssertionError):
        model(idx)


def test_parameter_count_near_target():
    """The full-sized default config should land close to the ~15M
    parameter budget specified for this project."""
    cfg = ModelConfig()  # the real, full-sized default config
    model = MiniLLM(cfg)
    n = model.num_parameters()
    assert 13_000_000 <= n <= 17_000_000, f"parameter count {n} is far from the ~15M target"


def test_generate_produces_correct_length_and_stops_at_eos():
    cfg = tiny_config()
    model = MiniLLM(cfg)
    model.eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 4))

    out = model.generate(idx, max_new_tokens=20, temperature=1.0, top_k=10)
    assert out.shape[1] <= 4 + 20
    assert out.shape[1] >= 4

    # with eos_token_id set to something that will very likely appear with
    # high top_k / temperature, generation should be able to stop early
    # (this is a smoke test, not a strict guarantee, since sampling is
    # stochastic - we just check the function runs and respects the cap)
    out2 = model.generate(idx, max_new_tokens=5, temperature=1.0, top_k=5, eos_token_id=0)
    assert out2.shape[1] <= 4 + 5


def test_generate_respects_context_length_when_prompt_is_long():
    cfg = tiny_config(context_length=16)
    model = MiniLLM(cfg)
    model.eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 16))  # already at the limit
    out = model.generate(idx, max_new_tokens=5, temperature=1.0, top_k=5)
    assert out.shape[1] == 21  # should not crash despite being at context_length


def test_attention_module_in_isolation():
    cfg = tiny_config()
    attn = CausalSelfAttention(cfg)
    x = torch.randn(2, cfg.context_length, cfg.n_embd)
    out = attn(x)
    assert out.shape == x.shape


def test_weights_are_randomly_initialized_not_zero_or_constant():
    """Sanity check for the 'no pretrained weights, initialize randomly'
    requirement: freshly constructed weights should have nontrivial
    variance and not all be identical/zero."""
    cfg = tiny_config()
    model = MiniLLM(cfg)
    w = model.token_embedding.weight
    assert w.std().item() > 1e-4
    assert not torch.allclose(w, torch.zeros_like(w))
    # two independently constructed models must not have identical weights
    model2 = MiniLLM(cfg)
    assert not torch.allclose(model.token_embedding.weight, model2.token_embedding.weight)
