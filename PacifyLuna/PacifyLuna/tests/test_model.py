"""Unit tests for MiniLLM architecture and decoding controls."""

import pytest
import torch

from minillm.config import ModelConfig
from minillm.model import MiniLLM, apply_repetition_penalty, top_k_top_p_filter
from minillm.utils import count_parameters


def test_default_param_count():
    cfg = ModelConfig()
    model = MiniLLM(cfg)
    n_params = count_parameters(model)
    assert 13_000_000 <= n_params <= 17_000_000


def test_forward_backward_and_ignore_index():
    cfg = ModelConfig(vocab_size=300, context_length=32, n_layer=2, n_head=4, n_embd=64)
    model = MiniLLM(cfg)
    x = torch.randint(0, 300, (2, 16))
    y = x.clone()
    y[:, :8] = -100
    logits, loss = model(x, y)
    assert logits.shape == (2, 16, 300)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_causal_mask_no_future_leakage():
    cfg = ModelConfig(vocab_size=300, context_length=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model = MiniLLM(cfg).eval()
    x1 = torch.randint(0, 300, (1, 10))
    x2 = x1.clone()
    x2[0, 7:] = (x2[0, 7:] + 1) % 300
    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)
    assert torch.allclose(l1[:, :7, :], l2[:, :7, :], atol=1e-5)


def test_generate_with_top_p_and_repetition_penalty():
    cfg = ModelConfig(vocab_size=300, context_length=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model = MiniLLM(cfg).eval()
    prompt = torch.randint(0, 300, (1, 6))
    out = model.generate(
        prompt,
        max_new_tokens=10,
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        repetition_penalty=1.2,
    )
    assert out.size(1) == 16


def test_repetition_penalty_and_top_p_helpers():
    logits = torch.tensor([[1.0, 2.0, 3.0, -1.0, 0.5]])
    penalized = apply_repetition_penalty(logits, torch.tensor([[2, 3]]), penalty=2.0)
    assert penalized[0, 2] == pytest.approx(1.5)
    assert penalized[0, 3] == pytest.approx(-2.0)
    filtered = top_k_top_p_filter(logits, top_k=0, top_p=0.6)
    assert torch.isfinite(filtered[0, 2])
