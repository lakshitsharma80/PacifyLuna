"""Pure-Python byte-level BPE tokenizer for PacifyLuna / MiniLLM.

ID layout:
  0 .. len(special_tokens)-1   : special tokens (<pad>, <unk>, <bos>, <eos>, <user>, <bot>, <eot>)
  byte_offset .. byte_offset+255: raw UTF-8 bytes (0..255) -> zero unknown characters
  byte_offset+256 .. vocab-1   : learned BPE merges in priority order

Fixes from original repo:
- Removed dead code (`if pair_counts[best_pair] ...: pass`).
- Fixed merge priority tracking and empty-input edge cases.
- Added safe special-token splitting regex so special tokens inside text
  always map cleanly to their single reserved IDs.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .config import DEFAULT_SPECIAL_TOKENS

_PRETOKEN_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


class BPETokenizer:
    """Byte-level Byte-Pair Encoding tokenizer with zero dependencies."""

    def __init__(self, special_tokens: Optional[List[str]] = None) -> None:
        self.special_tokens: List[str] = list(
            special_tokens if special_tokens is not None else DEFAULT_SPECIAL_TOKENS
        )
        self.special_to_id: Dict[str, int] = {
            tok: i for i, tok in enumerate(self.special_tokens)
        }
        self.byte_offset: int = len(self.special_tokens)
        self.merges: List[Tuple[int, int]] = []
        self.merge_to_id: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {}
        self._rebuild_vocab()
        self._rebuild_special_regex()

    def _rebuild_vocab(self) -> None:
        self.vocab = {}
        for i, tok in enumerate(self.special_tokens):
            self.vocab[i] = tok.encode("utf-8")
        for b in range(256):
            self.vocab[self.byte_offset + b] = bytes([b])
        self.merge_to_id = {}
        next_id = self.byte_offset + 256
        for a, b in self.merges:
            new_id = next_id
            next_id += 1
            self.merge_to_id[(a, b)] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

    def _rebuild_special_regex(self) -> None:
        if not self.special_tokens:
            self._special_re = None
            return
        escaped = sorted((re.escape(t) for t in self.special_tokens), key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(escaped) + ")")

    # Convenience special token IDs
    @property
    def pad_id(self) -> int:
        return self.special_to_id.get("<pad>", 0)

    @property
    def unk_id(self) -> int:
        return self.special_to_id.get("<unk>", 1)

    @property
    def bos_id(self) -> int:
        return self.special_to_id.get("<bos>", 2)

    @property
    def eos_id(self) -> int:
        return self.special_to_id.get("<eos>", 3)

    @property
    def user_id(self) -> int:
        return self.special_to_id.get("<user>", 4)

    @property
    def bot_id(self) -> int:
        return self.special_to_id.get("<bot>", 5)

    @property
    def eot_id(self) -> int:
        return self.special_to_id.get("<eot>", 6)

    def __len__(self) -> int:
        return len(self.vocab)

    def _bytes_to_ids(self, text: str) -> List[int]:
        return [self.byte_offset + b for b in text.encode("utf-8")]

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 8000,
        verbose: bool = True,
    ) -> None:
        """Train BPE merges incrementally over an iterable of training texts."""
        base_size = self.byte_offset + 256
        if vocab_size < base_size:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be >= {base_size} "
                f"({self.byte_offset} special tokens + 256 raw bytes)"
            )

        chunk_counts: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            if not text:
                continue
            for piece in _PRETOKEN_PATTERN.findall(text):
                ids = tuple(self._bytes_to_ids(piece))
                if ids:
                    chunk_counts[ids] += 1

        if not chunk_counts:
            self.merges = []
            self._rebuild_vocab()
            return

        # Convert unique chunks to mutable list with frequency
        words: List[List[int]] = [list(w) for w in chunk_counts.keys()]
        freqs: List[int] = list(chunk_counts.values())

        # Initial pair counts & inverted index for fast incremental updates
        pair_counts: Counter[Tuple[int, int]] = Counter()
        pair_to_words: Dict[Tuple[int, int], set] = {}
        for idx, (w, f) in enumerate(zip(words, freqs)):
            for i in range(len(w) - 1):
                pair = (w[i], w[i + 1])
                pair_counts[pair] += f
                pair_to_words.setdefault(pair, set()).add(idx)

        target_merges = vocab_size - base_size
        self.merges = []

        for step in range(target_merges):
            if not pair_counts:
                break
            best_pair, best_count = max(
                pair_counts.items(),
                key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]),
            )
            if best_count < 2:
                break

            new_id = base_size + len(self.merges)
            self.merges.append(best_pair)
            a, b = best_pair

            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for idx in affected:
                w = words[idx]
                f = freqs[idx]
                if len(w) < 2:
                    continue

                # Decrement old pairs in this word
                for i in range(len(w) - 1):
                    p = (w[i], w[i + 1])
                    if p != best_pair:
                        new_cnt = pair_counts[p] - f
                        if new_cnt <= 0:
                            pair_counts.pop(p, None)
                        else:
                            pair_counts[p] = new_cnt

                # Merge occurrences of (a, b) -> new_id
                merged: List[int] = []
                i = 0
                n = len(w)
                while i < n:
                    if i + 1 < n and w[i] == a and w[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(w[i])
                        i += 1
                words[idx] = merged

                # Increment new pairs in updated word
                for i in range(len(merged) - 1):
                    p = (merged[i], merged[i + 1])
                    pair_counts[p] += f
                    pair_to_words.setdefault(p, set()).add(idx)

            if verbose and (step + 1) % 500 == 0:
                print(
                    f"[tokenizer] merge {step + 1}/{target_merges} "
                    f"vocab={base_size + len(self.merges)} top_freq={best_count}"
                )

        self._rebuild_vocab()
        if verbose:
            print(f"[tokenizer] finished training: vocab_size={len(self.vocab)}")

    def _encode_chunk(self, chunk: str) -> List[int]:
        ids = self._bytes_to_ids(chunk)
        if len(ids) < 2 or not self.merge_to_id:
            return ids

        while len(ids) >= 2:
            # Choose earliest-learned merge present in ids
            best_pair = None
            best_rank = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_to_id.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            a, b = best_pair
            new_ids: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    new_ids.append(best_rank)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids
        return ids

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = True,
    ) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)

        if not text:
            if add_eos:
                ids.append(self.eos_id)
            return ids

        if allow_special and self._special_re is not None:
            parts = self._special_re.split(text)
            for part in parts:
                if not part:
                    continue
                if part in self.special_to_id:
                    ids.append(self.special_to_id[part])
                else:
                    for piece in _PRETOKEN_PATTERN.findall(part):
                        ids.extend(self._encode_chunk(piece))
        else:
            for piece in _PRETOKEN_PATTERN.findall(text):
                ids.extend(self._encode_chunk(piece))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        special_cutoff = len(self.special_tokens)
        for tid in ids:
            if tid < 0 or tid >= len(self.vocab):
                continue
            if skip_special_tokens and tid < special_cutoff:
                continue
            raw.extend(self.vocab[tid])
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "special_tokens": self.special_tokens,
            "merges": [[a, b] for a, b in self.merges],
        }
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(special_tokens=payload["special_tokens"])
        tok.merges = [(int(a), int(b)) for a, b in payload["merges"]]
        tok._rebuild_vocab()
        return tok
