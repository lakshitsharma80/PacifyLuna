"""
Tests for minillm.inference (ChatSession, generation) and minillm.quantize
(INT8 quantization + measured storage/RAM/speed benchmarking).

Run with:  pytest tests/test_inference.py -v

Note: the quantization/benchmark tests spawn real subprocesses (see
_bench_worker.py) and are therefore slower than the rest of the suite; they
are still fast enough (a few seconds) for a tiny test-sized model.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from minillm.config import ModelConfig, TokenizerConfig
from minillm.tokenizer import BPETokenizer
from minillm.model import MiniLLM
from minillm.inference import ChatSession
from minillm.utils import save_checkpoint, pick_device


SAMPLE_JSONL = os.path.join(os.path.dirname(__file__), "..", "data", "sample_conversations.jsonl")


@pytest.fixture
def tiny_model_and_tok():
    tok = BPETokenizer(TokenizerConfig(vocab_size=500))
    texts = []
    with open(SAMPLE_JSONL, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            for msg in obj["messages"]:
                texts.append(msg["content"])
    tok.train(texts, verbose=False)

    cfg = ModelConfig(vocab_size=len(tok), context_length=32, n_layer=1, n_head=2, n_embd=32, dropout=0.0)
    model = MiniLLM(cfg)
    model.eval()
    return model, tok


# --------------------------------------------------------------------------
# ChatSession / generation tests
# --------------------------------------------------------------------------

def test_chat_session_generates_text(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    session = ChatSession(model, tok, torch.device("cpu"), temperature=0.9, top_k=20, max_reply_tokens=15)
    session.add_user_turn("Hello there!")
    reply = session.generate_reply()
    assert isinstance(reply, str)
    # No special tokens should ever leak into the user-visible reply text
    for special in tok.special_tokens:
        assert special not in reply


def test_chat_session_reply_respects_max_tokens(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    session = ChatSession(model, tok, torch.device("cpu"), temperature=1.0, top_k=None, max_reply_tokens=5)
    session.add_user_turn("Tell me something")
    history_len_before = len(session.history)
    session.generate_reply()
    # Measure the cap directly in token-id space (how many ids this turn
    # actually appended to history): decoding then re-encoding the reply
    # text is not used here, because an undertrained/random model can
    # legitimately emit raw byte sequences that are not valid UTF-8, which
    # get replaced with U+FFFD on decode and would inflate a re-encoded
    # token count - that is a property of random text, not of this cap.
    tokens_added = len(session.history) - history_len_before
    # +1 for the leading <bot> turn marker, +1 for the trailing <eot>
    assert tokens_added <= 5 + 2


def test_chat_session_history_grows_and_truncates(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    session = ChatSession(model, tok, torch.device("cpu"), max_reply_tokens=10)
    for i in range(20):
        session.add_user_turn(f"This is message number {i} with some extra words to pad it out")
        session.generate_reply()
        assert len(session.history) <= model.cfg.context_length
    # <bos> must always be preserved at the front even after many truncations
    assert session.history[0] == tok.bos_id


def test_chat_session_reset_clears_history(tiny_model_and_tok):
    model, tok = tiny_model_and_tok
    session = ChatSession(model, tok, torch.device("cpu"))
    session.add_user_turn("hi")
    session.generate_reply()
    assert len(session.history) > 1
    session.reset()
    assert session.history == [tok.bos_id]


def test_generation_is_stochastic_with_temperature(tiny_model_and_tok):
    """With temperature > 0 and no fixed seed, two generations from the same
    prompt should (almost always) differ - this is a smoke test that
    sampling, not greedy argmax, is actually being used."""
    model, tok = tiny_model_and_tok
    idx = torch.tensor([tok.encode("hello", add_bos=True)])
    torch.manual_seed(1)
    out1 = model.generate(idx, max_new_tokens=20, temperature=1.2, top_k=None)
    torch.manual_seed(2)
    out2 = model.generate(idx, max_new_tokens=20, temperature=1.2, top_k=None)
    assert not torch.equal(out1, out2)


# --------------------------------------------------------------------------
# Quantization + benchmarking tests
# --------------------------------------------------------------------------

def test_quantized_model_runs_and_shrinks_file_size(tiny_model_and_tok, tmp_path):
    from minillm.quantize import quantize_model, save_quantized, measure_file_size

    model, tok = tiny_model_and_tok
    fp32_path = str(tmp_path / "fp32.pt")
    torch.save(model.state_dict(), fp32_path)

    q_model = quantize_model(model)
    int8_path = str(tmp_path / "int8.pt")
    save_quantized(q_model, int8_path)

    fp32_size = measure_file_size(fp32_path)
    int8_size = measure_file_size(int8_path)
    assert int8_size < fp32_size, "quantized checkpoint should be smaller on disk than fp32"

    # quantized model must still produce correctly shaped logits
    idx = torch.randint(0, model.cfg.vocab_size, (1, 8))
    with torch.no_grad():
        logits, _ = q_model(idx)
    assert logits.shape == (1, 8, model.cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_quantized_model_can_generate(tiny_model_and_tok):
    from minillm.quantize import quantize_model

    model, tok = tiny_model_and_tok
    q_model = quantize_model(model)
    idx = torch.tensor([tok.encode("hi", add_bos=True)])
    out = q_model.generate(idx, max_new_tokens=10, temperature=0.8, top_k=20)
    assert out.shape[1] == idx.shape[1] + 10


@pytest.mark.slow
def test_benchmark_reports_measured_not_estimated_numbers(tiny_model_and_tok, tmp_path):
    """Runs the real benchmark() function (which spawns subprocesses) end
    to end on a tiny model, and sanity-checks the shape/types of what it
    reports. This is the test that satisfies the project requirement to
    actually *measure* storage and RAM rather than claim numbers."""
    from minillm.quantize import benchmark

    model, tok = tiny_model_and_tok
    ckpt_path = str(tmp_path / "ckpt.pt")
    tok_path = str(tmp_path / "tok.json")
    save_checkpoint(ckpt_path, model, None, model.cfg, step=0, epoch=0, best_val_loss=0.0)
    tok.save(tok_path)

    results = benchmark(model, tok, checkpoint_path=ckpt_path, tokenizer_path=tok_path,
                         n_generate=5, verbose=False)

    assert results["fp32_file_bytes"] > 0
    assert results["int8_file_bytes"] > 0
    assert results["fp32_inference_peak_rss_bytes"] > 0
    assert results["int8_inference_peak_rss_bytes"] > 0
    assert results["fp32_tokens_per_sec"] > 0
    assert results["int8_tokens_per_sec"] > 0
    # the whole point of INT8 quantization: smaller file on disk
    assert results["int8_file_bytes"] < results["fp32_file_bytes"]
