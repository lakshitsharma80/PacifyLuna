"""Dataset loading, deduplication, conversation-level splitting, and loss masking.

Fixes & upgrades from original repo (GitHub Discussion #216652):
1. Conversation-level train/val splitting (no cutting a conversation in half!).
2. Automatic text cleaning & exact deduplication so the model doesn't memorize
   duplicate examples.
3. Two training modes:
   - mode="pretrain": next-token cross-entropy on all non-pad tokens.
   - mode="sft":      assistant-only loss masking! Only tokens inside
                      `<bot> ... <eot>` contribute to the loss; `<user>` prompts
                      and `<pad>` tokens are masked to -100 so the model learns
                      to *answer* rather than parrot prompts.
4. Built-in `overfit_test` support (kr1shhna's 20-conversation sanity check).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .tokenizer import BPETokenizer

_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize whitespace and strip stray control chars without hurting formatting."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def conversation_fingerprint(messages: Sequence[Dict[str, str]]) -> str:
    """Stable hash for exact deduplication of conversations."""
    normalized = "||".join(
        f"{m.get('role', '').strip().lower()}:{clean_text(m.get('content', '')).lower()}"
        for m in messages
    )
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def _normalize_role(role: str) -> str:
    r = role.strip().lower()
    if r in ("assistant", "bot", "gpt", "model"):
        return "assistant"
    if r in ("system",):
        return "system"
    return "user"


def load_records(
    path: str | Path,
    data_format: str = "auto",
    deduplicate: bool = True,
) -> List[Dict]:
    """Load JSONL conversations (`messages`), JSONL `text`, or plain text records."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")

    records: List[Dict] = []
    seen_hashes: set = set()

    if p.suffix.lower() == ".jsonl" or data_format in ("chat", "text"):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if p.suffix.lower() == ".jsonl":
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                        msgs = []
                        for m in obj["messages"]:
                            if not isinstance(m, dict):
                                continue
                            content = clean_text(str(m.get("content", "")))
                            if not content:
                                continue
                            msgs.append({
                                "role": _normalize_role(str(m.get("role", "user"))),
                                "content": content,
                            })
                        if not msgs:
                            continue
                        if deduplicate:
                            fp = conversation_fingerprint(msgs)
                            if fp in seen_hashes:
                                continue
                            seen_hashes.add(fp)
                        records.append({"type": "chat", "messages": msgs})
                    elif isinstance(obj, dict) and "text" in obj:
                        txt = clean_text(str(obj["text"]))
                        if not txt:
                            continue
                        if deduplicate:
                            fp = hashlib.sha1(txt.lower().encode("utf-8")).hexdigest()
                            if fp in seen_hashes:
                                continue
                            seen_hashes.add(fp)
                        records.append({"type": "text", "text": txt})
                else:
                    txt = clean_text(line)
                    if txt:
                        records.append({"type": "text", "text": txt})
    else:
        raw = clean_text(p.read_text(encoding="utf-8"))
        for block in raw.split("\n\n"):
            b = block.strip()
            if not b:
                continue
            if deduplicate:
                fp = hashlib.sha1(b.lower().encode("utf-8")).hexdigest()
                if fp in seen_hashes:
                    continue
                seen_hashes.add(fp)
            records.append({"type": "text", "text": b})

    return records


def record_to_plain_text(record: Dict) -> str:
    if record["type"] == "chat":
        return "\n".join(m["content"] for m in record["messages"])
    return record["text"]


def load_raw_texts_for_tokenizer_training(
    path: str | Path,
    deduplicate: bool = True,
) -> List[str]:
    return [record_to_plain_text(r) for r in load_records(path, deduplicate=deduplicate)]


def encode_record_with_mask(
    record: Dict,
    tok: BPETokenizer,
    mode: str = "sft",
) -> Tuple[List[int], List[int]]:
    """Encode a single record into (input_ids, loss_mask).

    loss_mask[i] == 1 means position i should contribute to cross-entropy loss;
    0 means masked out (ignored via -100).
    """
    if record["type"] == "text":
        ids = [tok.bos_id] + tok.encode(record["text"], allow_special=False) + [tok.eos_id]
        return ids, [1] * len(ids)

    ids: List[int] = [tok.bos_id]
    mask: List[int] = [1 if mode == "pretrain" else 0]

    for msg in record["messages"]:
        role = msg["role"]
        content_ids = tok.encode(msg["content"], allow_special=False)
        if role == "assistant":
            role_tok = tok.bot_id
            # In SFT mode, predict assistant content + <eot>
            ids.append(role_tok)
            mask.append(1 if mode == "pretrain" else 0)
            ids.extend(content_ids)
            mask.extend([1] * len(content_ids))
            ids.append(tok.eot_id)
            mask.append(1)
        else:
            role_tok = tok.user_id
            ids.append(role_tok)
            mask.append(1 if mode == "pretrain" else 0)
            ids.extend(content_ids)
            mask.extend([1 if mode == "pretrain" else 0] * len(content_ids))
            ids.append(tok.eot_id)
            mask.append(1 if mode == "pretrain" else 0)

    ids.append(tok.eos_id)
    mask.append(1 if mode == "pretrain" else 0)
    return ids, mask


def split_records(
    records: Sequence[Dict],
    val_fraction: float = 0.1,
    seed: int = 1337,
) -> Tuple[List[Dict], List[Dict]]:
    """Deterministic conversation-level split so train/val never leak."""
    items = list(records)
    if len(items) < 2 or val_fraction <= 0.0:
        return items, items[:1]
    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, int(round(len(items) * val_fraction)))
    n_val = min(n_val, len(items) - 1)
    return items[n_val:], items[:n_val]


class TokenBlockDataset(Dataset):
    """Fixed-length (context_length) dataset supporting both pretrain & SFT masking.

    - For mode="pretrain": packs tokenized documents into a continuous stream and
      slices non-overlapping context_length windows.
    - For mode="sft": keeps each conversation cleanly bounded (truncating long ones
      to context_length+1) and masks prompt/pad targets with -100 so loss is ONLY
      computed on assistant responses!
    """

    def __init__(
        self,
        token_ids: Sequence[int],
        loss_mask: Optional[Sequence[int]],
        context_length: int,
        pad_id: int = 0,
        examples: Optional[List[Tuple[List[int], List[int]]]] = None,
        mode: str = "sft",
        seed: int = 1337,
    ) -> None:
        self.context_length = context_length
        self.pad_id = pad_id
        self.mode = mode
        self.samples: List[Tuple[List[int], List[int]]] = []

        if mode == "sft" and examples is not None:
            for ids, mask in examples:
                if len(ids) < 2:
                    continue
                if len(ids) <= context_length + 1:
                    self._add_padded_example(ids, mask)
                else:
                    # Sliding window fallback for unusually long conversations
                    stride = max(context_length // 2, 1)
                    for start in range(0, len(ids) - 1, stride):
                        chunk_ids = ids[start : start + context_length + 1]
                        chunk_mask = mask[start : start + context_length + 1]
                        if any(m == 1 for m in chunk_mask[1:]):
                            self._add_padded_example(chunk_ids, chunk_mask)
                        if start + context_length + 1 >= len(ids):
                            break
        else:
            # Packed stream for pretraining
            ids = list(token_ids)
            mask = list(loss_mask) if loss_mask is not None else [1] * len(ids)
            if len(ids) < 2:
                return
            max_offset = min(context_length // 4, max(len(ids) - context_length - 1, 0))
            offset = random.Random(seed).randint(0, max_offset) if max_offset > 0 else 0
            pos = offset
            while pos < len(ids) - 1:
                chunk_ids = ids[pos : pos + context_length + 1]
                chunk_mask = mask[pos : pos + context_length + 1]
                if len(chunk_ids) < 2:
                    break
                self._add_padded_example(chunk_ids, chunk_mask)
                pos += context_length

    def _add_padded_example(self, ids: Sequence[int], mask: Sequence[int]) -> None:
        target_len = self.context_length + 1
        x_full = list(ids[:target_len])
        m_full = list(mask[:target_len])
        if len(x_full) < target_len:
            pad_n = target_len - len(x_full)
            x_full.extend([self.pad_id] * pad_n)
            m_full.extend([0] * pad_n)

        inp = x_full[:-1]
        tgt = [
            x_full[i + 1] if m_full[i + 1] == 1 else -100
            for i in range(self.context_length)
        ]
        # Skip degenerate windows with zero supervised tokens
        if all(t == -100 for t in tgt):
            return
        self.samples.append((inp, tgt))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        inp, tgt = self.samples[idx]
        return (
            torch.tensor(inp, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long),
        )


def build_dataset_from_records(
    records: Sequence[Dict],
    tok: BPETokenizer,
    context_length: int,
    mode: str = "sft",
    seed: int = 1337,
) -> Tuple[TokenBlockDataset, Dict[str, int]]:
    """Build a TokenBlockDataset + stats dictionary (total tokens, supervised tokens)."""
    flat_ids: List[int] = []
    flat_mask: List[int] = []
    examples: List[Tuple[List[int], List[int]]] = []
    supervised_tokens = 0
    total_tokens = 0

    for rec in records:
        ids, mask = encode_record_with_mask(rec, tok, mode=mode)
        total_tokens += len(ids)
        supervised_tokens += sum(mask)
        if mode == "sft":
            examples.append((ids, mask))
        else:
            flat_ids.extend(ids)
            flat_mask.extend(mask)

    ds = TokenBlockDataset(
        token_ids=flat_ids,
        loss_mask=flat_mask,
        context_length=context_length,
        pad_id=tok.pad_id,
        examples=examples if mode == "sft" else None,
        mode=mode,
        seed=seed,
    )
    stats = {
        "num_records": len(records),
        "total_tokens": total_tokens,
        "supervised_tokens": supervised_tokens,
        "num_blocks": len(ds),
    }
    return ds, stats


def build_train_val_datasets(
    train_path: str | Path,
    val_path: str | Path,
    tok: BPETokenizer,
    context_length: int,
    data_format: str = "auto",
    val_fraction: float = 0.1,
    mode: str = "sft",
    deduplicate: bool = True,
    overfit_test: int = 0,
    seed: int = 1337,
) -> Tuple[TokenBlockDataset, TokenBlockDataset, Dict[str, Dict[str, int]]]:
    """Load, clean, deduplicate, and build train/val datasets."""
    train_recs = load_records(train_path, data_format=data_format, deduplicate=deduplicate)

    if overfit_test > 0:
        subset = train_recs[:overfit_test]
        if not subset:
            raise ValueError("No records loaded for overfit_test!")
        train_ds, train_stats = build_dataset_from_records(
            subset, tok, context_length, mode=mode, seed=seed
        )
        # In overfit sanity test, val == train so we confirm memorization directly
        return train_ds, train_ds, {"train": train_stats, "val": train_stats}

    val_p = Path(val_path) if val_path else None
    if val_p is not None and val_p.exists() and val_p.resolve() != Path(train_path).resolve():
        val_recs = load_records(val_p, data_format=data_format, deduplicate=deduplicate)
    else:
        train_recs, val_recs = split_records(train_recs, val_fraction=val_fraction, seed=seed)

    train_ds, train_stats = build_dataset_from_records(
        train_recs, tok, context_length, mode=mode, seed=seed
    )
    val_ds, val_stats = build_dataset_from_records(
        val_recs, tok, context_length, mode=mode, seed=seed + 1
    )
    return train_ds, val_ds, {"train": train_stats, "val": val_stats}
