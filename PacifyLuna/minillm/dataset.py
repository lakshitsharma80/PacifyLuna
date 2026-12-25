"""
dataset.py
==========
Turns raw training data (JSONL conversations or plain text) into tensors of
token ids the model can learn from.

--------------------------------------------------------------------------
SUPPORTED FORMATS
--------------------------------------------------------------------------
1. JSONL conversational format (recommended for a chat assistant), one
   conversation per line:

       {"messages": [{"role": "user", "content": "Hi, how are you?"},
                      {"role": "assistant", "content": "I'm doing well!"}]}

   Each conversation is rendered into a single token stream as:

       <bos> <user> Hi, how are you? <eot> <bot> I'm doing well! <eot> <eos>

   The <user>/<bot>/<eot> special tokens (see tokenizer.py) are what let the
   model learn the *structure* of a conversation (whose turn is it, when
   does a turn end) rather than just raw, unstructured text.

2. Plain text format: one training document per line (or the whole file
   treated as one long stream, configurable), useful for pretraining-style
   data (e.g. explanations of concepts) that is not turn-structured.

--------------------------------------------------------------------------
NEXT-TOKEN PREDICTION TARGETS
--------------------------------------------------------------------------
For a tokenized sequence of ids [t0, t1, t2, ..., tn], the model is trained
with:
    input   = [t0, t1, ..., t(n-1)]
    target  = [t1, t2, ..., tn]
i.e. target[i] = input[i+1] - the model's job at every position is to
predict the very next token. We build these (input, target) pairs here.
--------------------------------------------------------------------------
"""

from __future__ import annotations
import json
import os
import random
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from .tokenizer import BPETokenizer


def _render_conversation(messages: List[dict], tok: BPETokenizer) -> List[int]:
    """Turn a list of {"role", "content"} dicts into one flat list of token
    ids, wrapping each turn with the structural special tokens."""
    ids = [tok.bos_id]
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        turn_token = tok.bot_id if role in ("assistant", "bot") else tok.user_id
        ids.append(turn_token)
        ids.extend(tok.encode(content))
        ids.append(tok.eot_id)
    ids.append(tok.eos_id)
    return ids


def load_raw_texts_for_tokenizer_training(paths: List[str]) -> List[str]:
    """Read one or more JSONL/text files and return a flat list of plain
    strings (conversation turns, or text lines), suitable for *training the
    tokenizer itself* (BPETokenizer.train expects raw strings, not ids).
    """
    texts = []
    for path in paths:
        if not os.path.exists(path):
            continue
        fmt = _detect_format(path)
        with open(path, encoding="utf-8") as f:
            if fmt == "jsonl":
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    for msg in obj.get("messages", []):
                        texts.append(msg.get("content", ""))
            else:
                for line in f:
                    line = line.rstrip("\n")
                    if line:
                        texts.append(line)
    return texts


def _detect_format(path: str) -> str:
    if path.endswith(".jsonl") or path.endswith(".json"):
        return "jsonl"
    return "text"


def tokenize_file(path: str, tok: BPETokenizer, data_format: str = "auto") -> List[int]:
    """Tokenize an entire training file into one flat list of token ids
    (conversations/documents are concatenated, each already terminated by
    <eos> so the model learns where one example ends and the next begins).
    """
    fmt = data_format if data_format != "auto" else _detect_format(path)
    all_ids: List[int] = []
    with open(path, encoding="utf-8") as f:
        if fmt == "jsonl":
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                messages = obj.get("messages")
                if messages:
                    all_ids.extend(_render_conversation(messages, tok))
                else:
                    # fall back: a bare {"text": "..."} line
                    text = obj.get("text", "")
                    all_ids.extend([tok.bos_id] + tok.encode(text) + [tok.eos_id])
        else:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                all_ids.extend([tok.bos_id] + tok.encode(line) + [tok.eos_id])
    return all_ids


class TokenBlockDataset(Dataset):
    """A dataset of fixed-length (context_length) blocks of token ids,
    carved out of one long concatenated token stream.

    We slice with a stride of `context_length` (non-overlapping blocks) to
    keep one epoch's size predictable and bounded; __getitem__ also supports
    a random offset at construction time so repeated epochs over a small
    dataset see slightly different block boundaries.
    """

    def __init__(self, token_ids: List[int], context_length: int, pad_id: int, seed: int = 0):
        self.context_length = context_length
        self.pad_id = pad_id
        rng = random.Random(seed)
        # Randomize the starting offset once per dataset construction so
        # that, across epochs (each re-constructing or reusing this with a
        # different seed upstream), block boundaries shift slightly -
        # a cheap form of data augmentation for a small corpus.
        max_offset = min(context_length - 1, max(0, len(token_ids) - 1))
        offset = rng.randint(0, max_offset) if max_offset > 0 else 0
        self.ids = token_ids[offset:]

    def __len__(self):
        # need context_length+1 ids to form one (input, target) pair
        n = max(0, (len(self.ids) - 1) // self.context_length)
        return max(n, 0)

    def __getitem__(self, i) -> Tuple[torch.Tensor, torch.Tensor]:
        start = i * self.context_length
        chunk = self.ids[start: start + self.context_length + 1]
        if len(chunk) < self.context_length + 1:
            chunk = chunk + [self.pad_id] * (self.context_length + 1 - len(chunk))
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        # Mask loss on positions whose *target* is padding - the model
        # should never be penalized for failing to predict padding.
        y = torch.where(y == self.pad_id, torch.full_like(y, -100), y)
        return x, y


def build_train_val_datasets(train_ids: List[int], val_ids: List[int], context_length: int,
                              pad_id: int, seed: int = 1337):
    train_ds = TokenBlockDataset(train_ids, context_length, pad_id, seed=seed)
    val_ds = TokenBlockDataset(val_ids, context_length, pad_id, seed=seed + 1)
    return train_ds, val_ds


def split_train_val(token_ids: List[int], val_fraction: float) -> Tuple[List[int], List[int]]:
    """Simple deterministic split: last `val_fraction` of the token stream
    becomes validation data. We split *after* tokenizing the whole file in
    document order, so validation examples are conversations the model
    never trained on, not just token windows that happen to overlap.
    """
    n_val = max(1, int(len(token_ids) * val_fraction))
    return token_ids[:-n_val], token_ids[-n_val:]
