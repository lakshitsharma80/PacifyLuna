"""Unit tests for inference and the fixed quantized checkpoint round-trip."""

from pathlib import Path

from minillm.config import ModelConfig
from minillm.inference import ChatSession, load_model_and_tokenizer
from minillm.model import MiniLLM
from minillm.quantize import quantize_model, save_quantized
from minillm.tokenizer import BPETokenizer


def test_quantized_save_and_reload_roundtrip(tmp_path: Path):
    """Regression test for original KeyError: 'model_config' bug."""
    tok = BPETokenizer()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    cfg = ModelConfig(vocab_size=len(tok), context_length=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    model = MiniLLM(cfg).eval()
    q_model = quantize_model(model)

    q_path = tmp_path / "model_int8.pt"
    save_quantized(q_model, cfg, q_path)

    loaded_model, loaded_tok, dev = load_model_and_tokenizer(q_path, tokenizer_path=tok_path, quantized=True)
    assert dev.type == "cpu"
    assert len(loaded_tok) == len(tok)

    session = ChatSession(loaded_model, loaded_tok, dev, max_history_tokens=28)
    session.add_user_turn("Hello!")
    reply = session.generate_reply(max_new_tokens=8, temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.1)
    assert isinstance(reply, str)
