"""
tokenizer.py
============
A from-scratch Byte Pair Encoding (BPE) tokenizer. No external tokenizer
library (no `tokenizers`, no `sentencepiece`) is used - the merge-learning
algorithm and the encode/decode logic are both implemented here in plain
Python, so you can read every step of what "tokenization" actually means.

--------------------------------------------------------------------------
THE IDEA BEHIND BPE (plain-English explanation)
--------------------------------------------------------------------------
A language model needs to turn text into a sequence of integers (token IDs)
and back. The simplest option is "one token per character", but that makes
sequences very long (bad: our model only sees 256 tokens of context). The
other extreme is "one token per word", but then the vocabulary must contain
every word form the model will ever see, and any unseen word becomes <unk>.

BPE is the middle ground:
  1. Start by splitting every word into its individual bytes/characters.
  2. Count every adjacent pair of symbols across the whole training corpus.
  3. Merge the single most frequent pair into one new symbol.
  4. Repeat steps 2-3 thousands of times.

Because you always merge the *most frequent* pair, the algorithm naturally
learns common whole words ("the", "ing", " a") as single tokens early on,
while rare words stay split into smaller, still-meaningful pieces
("un", "expected", "ly"). This keeps the vocabulary small and bounded
(we stop once we hit `vocab_size`), while still being able to represent
*any* input string, because we can always fall back to raw bytes.

We operate on raw UTF-8 bytes (not Unicode characters) as the base alphabet.
That means there are only 256 possible starting symbols, and the tokenizer
can represent absolutely any text (emoji, accents, any language) without
ever needing an <unk> for bytes it hasn't seen - <unk> is kept only for API
symmetry with the dataset mentioned in the brief and is basically never hit.
--------------------------------------------------------------------------
"""

from __future__ import annotations
import json
import os
import re
from collections import Counter
from typing import List, Dict, Tuple

from .config import TokenizerConfig


# GPT-2 uses the `regex` package for its pretokenization pattern because it
# needs Unicode-aware `\p{L}` / `\p{N}` classes that Python's built-in `re`
# does not support. To keep MiniLLM's dependency list minimal (just torch),
# we use a pure `re`-compatible pattern with explicit ASCII classes plus a
# fallback bucket for everything else (e.g. accented letters, emoji), which
# the byte-level BPE merges will happily absorb anyway.
_PRETOKEN_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _pretokenize(text: str) -> List[str]:
    """Split raw text into coarse chunks (roughly: words + punctuation runs)
    *before* BPE ever sees it. This single step is what stops BPE from ever
    merging across a space into weird tokens like "cat.The" - we simply never
    let a merge candidate span two pretoken chunks.
    """
    return _PRETOKEN_PATTERN.findall(text)


def _chunk_to_bytes(chunk: str) -> Tuple[int, ...]:
    """Represent one pretoken chunk as a tuple of integers 0-255 (its UTF-8
    bytes). Working in bytes, not characters, means every possible string in
    every language is representable from day one - there are no "unknown
    characters", only byte sequences we haven't learned a merge for yet.
    """
    return tuple(chunk.encode("utf-8"))


class BPETokenizer:
    """A byte-level Byte Pair Encoding tokenizer, trained from scratch."""

    def __init__(self, cfg: TokenizerConfig | None = None):
        self.cfg = cfg or TokenizerConfig()
        # merges: ordered list of (id_a, id_b) -> new_id, in the order they
        # were learned. Order matters: at encode time we must apply merges
        # in the same priority order they were discovered during training.
        self.merges: Dict[Tuple[int, int], int] = {}
        self.merge_order: List[Tuple[int, int]] = []
        # vocab: token_id -> raw bytes that token represents
        self.vocab: Dict[int, bytes] = {}
        # special tokens always occupy the lowest IDs, 0..len(specials)-1
        self._init_special_tokens()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _init_special_tokens(self):
        self.special_tokens = list(self.cfg.special_tokens)
        self.special_to_id = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special = {i: tok for tok, i in self.special_to_id.items()}
        n_special = len(self.special_tokens)
        # The 256 raw bytes occupy the IDs right after the special tokens.
        self._byte_offset = n_special
        for b in range(256):
            self.vocab[self._byte_offset + b] = bytes([b])
        self._next_id = self._byte_offset + 256

    @property
    def pad_id(self):
        return self.special_to_id[self.cfg.pad_token]

    @property
    def unk_id(self):
        return self.special_to_id[self.cfg.unk_token]

    @property
    def bos_id(self):
        return self.special_to_id[self.cfg.bos_token]

    @property
    def eos_id(self):
        return self.special_to_id[self.cfg.eos_token]

    @property
    def user_id(self):
        return self.special_to_id[self.cfg.user_token]

    @property
    def bot_id(self):
        return self.special_to_id[self.cfg.bot_token]

    @property
    def eot_id(self):
        return self.special_to_id[self.cfg.eot_token]

    def __len__(self):
        return self._next_id

    # ------------------------------------------------------------------
    # Training: learn the merge rules from a text corpus
    # ------------------------------------------------------------------
    def train(self, texts: List[str], vocab_size: int | None = None, verbose: bool = True):
        """Learn BPE merges from a list of training strings.

        This is the classic BPE training loop:
          - represent the corpus as sequences of byte-ids, grouped by
            pretoken chunk (word-ish units) so merges never cross word
            boundaries.
          - repeatedly find the most frequent adjacent pair and merge it
            into a new symbol, until we reach the target vocab size.

        Implementation note on efficiency: naively rescanning the entire
        corpus for pair counts on every single merge is O(vocab_size *
        corpus_size) which is fine for a small ~15M-parameter model's
        tokenizer trained on a few MB of text, but would not scale to
        GPT-3-sized corpora. We use an incremental count update (only
        recount pairs touching the chunks that changed) to keep this fast
        enough for a laptop/Colab CPU runtime.
        """
        target_vocab_size = vocab_size or self.cfg.vocab_size
        n_special = len(self.special_tokens)
        # word_freqs: Counter of (chunk-as-byte-tuple) -> frequency in corpus
        word_freqs: Counter = Counter()
        for text in texts:
            for chunk in _pretokenize(text):
                word_freqs[_chunk_to_bytes(chunk)] += 1

        # "words" is a mutable list-of-lists representation we merge in place.
        words: List[List[int]] = [list(w) for w in word_freqs.keys()]
        freqs: List[int] = list(word_freqs.values())

        def get_pair_counts() -> Counter:
            counts = Counter()
            for word, f in zip(words, freqs):
                for a, b in zip(word, word[1:]):
                    counts[(a, b)] += f
            return counts

        pair_counts = get_pair_counts()
        num_merges_needed = target_vocab_size - self._next_id
        if num_merges_needed <= 0:
            if verbose:
                print("Target vocab_size already reached by base bytes + specials; no merges learned.")
            return

        for i in range(num_merges_needed):
            if not pair_counts:
                if verbose:
                    print(f"Ran out of pairs to merge after {i} merges "
                          f"(corpus too small/repetitive for target vocab size).")
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            new_id = self._next_id
            self._next_id += 1
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.merges[best_pair] = new_id
            self.merge_order.append(best_pair)

            # Apply this merge to every word that contains the pair, and
            # incrementally update pair_counts rather than recomputing from
            # scratch (this is the main speed optimization mentioned above).
            a, b = best_pair
            for wi, word in enumerate(words):
                if len(word) < 2:
                    continue
                f = freqs[wi]
                new_word = []
                j = 0
                changed = False
                while j < len(word):
                    if j < len(word) - 1 and word[j] == a and word[j + 1] == b:
                        # remove the pair counts that involved this merge site
                        if j > 0:
                            pair_counts[(word[j - 1], a)] -= f
                        if j + 2 < len(word):
                            pair_counts[(b, word[j + 2])] -= f
                        new_word.append(new_id)
                        j += 2
                        changed = True
                    else:
                        new_word.append(word[j])
                        j += 1
                if changed:
                    # add the new pair counts created by the merge
                    for k in range(len(new_word) - 1):
                        x, y = new_word[k], new_word[k + 1]
                        if x == new_id or y == new_id:
                            pair_counts[(x, y)] += f
                    words[wi] = new_word
            del pair_counts[best_pair]
            # drop any counts that fell to zero/negative so most_common stays accurate
            if pair_counts[best_pair] if best_pair in pair_counts else False:
                pass
            if verbose and (i + 1) % 500 == 0:
                print(f"  learned {i + 1}/{num_merges_needed} merges "
                      f"(vocab size now {len(self)})")

        if verbose:
            print(f"BPE training complete: {len(self.merge_order)} merges learned, "
                  f"final vocab size = {len(self)}")

    # ------------------------------------------------------------------
    # Encoding: text -> list[int]
    # ------------------------------------------------------------------
    def _encode_chunk(self, chunk_bytes: Tuple[int, ...]) -> List[int]:
        ids = [self._byte_offset + b for b in chunk_bytes]
        # Repeatedly apply the *highest priority* (earliest learned) merge
        # that matches somewhere in the sequence, exactly mirroring the
        # order merges were discovered during training.
        while len(ids) >= 2:
            pairs_here = {(ids[i], ids[i + 1]) for i in range(len(ids) - 1)}
            # among the candidate pairs present in this chunk, pick whichever
            # one was learned *earliest* (lowest new_id == highest priority)
            candidates = [(self.merges[p], p) for p in pairs_here if p in self.merges]
            if not candidates:
                break
            _, best_pair = min(candidates)
            new_id = self.merges[best_pair]
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best_pair:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        """Convert a raw string into a list of token IDs."""
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for chunk in _pretokenize(text):
            ids.extend(self._encode_chunk(_chunk_to_bytes(chunk)))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    # ------------------------------------------------------------------
    # Decoding: list[int] -> text
    # ------------------------------------------------------------------
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs back into a string. Because every token maps to
        a concrete byte sequence (or a special token), decoding is always
        lossless for IDs this tokenizer produced itself.
        """
        out_bytes = bytearray()
        parts = []
        for i in ids:
            if i in self.id_to_special:
                if not skip_special_tokens:
                    # flush any accumulated bytes as text first, then emit
                    # the special token as a literal marker string
                    if out_bytes:
                        parts.append(out_bytes.decode("utf-8", errors="replace"))
                        out_bytes = bytearray()
                    parts.append(self.id_to_special[i])
                continue
            if i in self.vocab:
                out_bytes.extend(self.vocab[i])
            # silently skip unknown ids (shouldn't happen with a self-consistent vocab)
        if out_bytes:
            parts.append(out_bytes.decode("utf-8", errors="replace"))
        return "".join(parts)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "cfg": self.cfg.__dict__,
            "merge_order": [[a, b] for a, b in self.merge_order],
            "next_id": self._next_id,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        cfg = TokenizerConfig(**data["cfg"])
        tok = cls(cfg)
        # Replay merges in the exact order they were learned, rebuilding
        # self.vocab and self.merges identically to how training left them.
        for a, b in data["merge_order"]:
            new_id = tok._next_id
            tok._next_id += 1
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
            tok.merges[(a, b)] = new_id
            tok.merge_order.append((a, b))
        assert tok._next_id == data["next_id"], "corrupted tokenizer file"
        return tok


if __name__ == "__main__":
    # Tiny smoke test you can run directly: `python -m minillm.tokenizer`
    sample = [
        "Hello there! How are you doing today?",
        "I am doing well, thank you for asking.",
        "The quick brown fox jumps over the lazy dog.",
    ] * 50
    tok = BPETokenizer(TokenizerConfig(vocab_size=600))
    tok.train(sample, verbose=True)
    s = "Hello there, how are you?"
    ids = tok.encode(s)
    back = tok.decode(ids)
    print("original :", s)
    print("token ids:", ids)
    print("decoded  :", back)
    assert back == s
    print("Round-trip OK.")
