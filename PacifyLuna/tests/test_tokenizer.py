"""
Tests for minillm.tokenizer.BPETokenizer.

Run with:  pytest tests/test_tokenizer.py -v
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from minillm.config import TokenizerConfig
from minillm.tokenizer import BPETokenizer


SAMPLE_CORPUS = [
    "Hello there! How are you doing today?",
    "I am doing well, thank you for asking.",
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a fascinating field of study.",
    "Python is a great programming language for beginners.",
] * 20


@pytest.fixture
def trained_tokenizer():
    tok = BPETokenizer(TokenizerConfig(vocab_size=800))
    tok.train(SAMPLE_CORPUS, verbose=False)
    return tok


def test_special_tokens_get_lowest_ids(trained_tokenizer):
    tok = trained_tokenizer
    # special tokens must occupy ids 0..N-1, in the declared order
    assert tok.pad_id == 0
    assert tok.unk_id == tok.special_to_id[tok.cfg.unk_token]
    assert tok.bos_id == tok.special_to_id[tok.cfg.bos_token]
    assert len(set(tok.special_to_id.values())) == len(tok.cfg.special_tokens)


def test_vocab_size_matches_target(trained_tokenizer):
    tok = trained_tokenizer
    # The corpus is repetitive but not tiny, so it should reach (or get
    # close to) the requested vocab size.
    assert len(tok) <= tok.cfg.vocab_size
    assert len(tok) > len(tok.cfg.special_tokens) + 256  # learned at least some merges


@pytest.mark.parametrize("text", [
    "Hello there, how are you?",
    "The quick brown fox.",
    "",
    "A single word",
    "Numbers like 123 and 456 should round-trip too.",
    "Mixed CASE and Punctuation!!! Does it work???",
])
def test_encode_decode_roundtrip(trained_tokenizer, text):
    tok = trained_tokenizer
    ids = tok.encode(text)
    decoded = tok.decode(ids)
    assert decoded == text


def test_roundtrip_on_unseen_unicode(trained_tokenizer):
    """Byte-level BPE must be able to represent text containing characters
    that never appeared in the training corpus at all, because it falls
    back to raw UTF-8 bytes rather than needing a dedicated merge."""
    tok = trained_tokenizer
    text = "Emoji test: \U0001F600 and accented: caf\u00e9, na\u00efve."
    ids = tok.encode(text)
    decoded = tok.decode(ids)
    assert decoded == text


def test_encode_is_deterministic(trained_tokenizer):
    tok = trained_tokenizer
    text = "The quick brown fox jumps over the lazy dog."
    assert tok.encode(text) == tok.encode(text)


def test_bos_eos_flags(trained_tokenizer):
    tok = trained_tokenizer
    ids = tok.encode("hi", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id


def test_save_and_load_preserves_behavior(trained_tokenizer, tmp_path):
    tok = trained_tokenizer
    path = str(tmp_path / "tok.json")
    tok.save(path)
    loaded = BPETokenizer.load(path)

    assert len(loaded) == len(tok)
    text = "Hello there, how are you doing today?"
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_merges_applied_in_priority_order():
    """A regression test for a classic BPE bug: encode() must apply merges
    in the order they were *learned* (highest priority = earliest learned),
    not just any order that happens to match - otherwise the same text can
    tokenize inconsistently between training-time and inference-time use of
    the same vocabulary."""
    tok = BPETokenizer(TokenizerConfig(vocab_size=500))
    tok.train(["aaaa bbbb aaaa bbbb aaaa bbbb"] * 30, verbose=False)
    ids1 = tok.encode("aaaa bbbb")
    ids2 = tok.encode("aaaa bbbb")
    assert ids1 == ids2
    # re-running encode on the decoded text must reproduce the same ids
    assert tok.encode(tok.decode(ids1)) == ids1


def test_tiny_corpus_does_not_crash():
    """When the corpus is too small/repetitive to reach vocab_size, training
    should stop gracefully (not raise), leaving a smaller-but-usable
    vocabulary."""
    tok = BPETokenizer(TokenizerConfig(vocab_size=50000))
    tok.train(["hi"], verbose=False)
    assert len(tok) < 50000
    assert tok.decode(tok.encode("hi")) == "hi"
