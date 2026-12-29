"""Unit tests for the byte-level BPE tokenizer."""

from pathlib import Path
import pytest

from minillm.tokenizer import BPETokenizer


def test_special_token_ids():
    tok = BPETokenizer()
    assert tok.pad_id == 0
    assert tok.unk_id == 1
    assert tok.bos_id == 2
    assert tok.eos_id == 3
    assert tok.user_id == 4
    assert tok.bot_id == 5
    assert tok.eot_id == 6


@pytest.mark.parametrize(
    "text",
    [
        "Hello, world!",
        "12 + 34 = 46\nNext line.",
        "Emoji test: 🚀✨🧠 & café résumé",
        "<user>Hi<eot><bot>Hey!<eot>",
    ],
)
def test_encode_decode_roundtrip(text):
    tok = BPETokenizer()
    tok.train(
        ["Hello, world! Hello Luna. " * 10, "12 + 34 = 46 café résumé " * 10],
        vocab_size=300,
        verbose=False,
    )
    ids = tok.encode(text, add_bos=False, add_eos=False, allow_special=True)
    decoded = tok.decode(ids, skip_special_tokens=False)
    assert decoded == text


def test_save_and_load_parity(tmp_path: Path):
    tok = BPETokenizer()
    tok.train(["PacifyLuna training tokenizer test " * 8], vocab_size=290, verbose=False)
    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    sample = "PacifyLuna training test!"
    assert tok.encode(sample) == loaded.encode(sample)
    assert len(tok) == len(loaded)


def test_tiny_corpus():
    tok = BPETokenizer()
    tok.train(["a"], vocab_size=280, verbose=False)
    assert len(tok) >= 263
    assert tok.decode(tok.encode("a")) == "a"
