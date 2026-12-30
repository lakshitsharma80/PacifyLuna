"""Download, clean, deduplicate, and split public datasets for PacifyLuna.

Sources:
- Databricks Dolly 15K (CC BY-SA 3.0) — instruction / conversational pairs
- OpenAI GSM8K (MIT) — step-by-step arithmetic reasoning

Upgrades from original repo:
- Exact deduplication across all merged sources (Discussion #216652 checklist).
- Whitespace normalization & empty-record filtering.
- Deterministic conversation-level train/val split (95/5 by default).
- Optional --max_dolly / --max_gsm8k caps for quick Colab smoke runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

from .dataset import clean_text, conversation_fingerprint

DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/"
    "resolve/main/databricks-dolly-15k.jsonl"
)
GSM8K_TRAIN_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/train.jsonl"
)

_CALC_MARKUP_RE = re.compile(r"<<[^>]*>>")


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[prepare_data] using cached {dest}")
        return dest
    print(f"[prepare_data] downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def format_dolly_record(obj: Dict) -> Dict | None:
    instruction = clean_text(str(obj.get("instruction", "")))
    context = clean_text(str(obj.get("context", "")))
    response = clean_text(str(obj.get("response", "")))
    if not instruction or not response:
        return None
    user_text = f"{instruction}\n\nContext:\n{context}" if context else instruction
    return {
        "messages": [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": response},
        ]
    }


def format_gsm8k_record(obj: Dict) -> Dict | None:
    question = clean_text(str(obj.get("question", "")))
    answer = str(obj.get("answer", ""))
    if not question or not answer.strip():
        return None
    cleaned = _CALC_MARKUP_RE.sub("", answer)
    if "####" in cleaned:
        reasoning, final_ans = cleaned.split("####", 1)
        reasoning = clean_text(reasoning)
        final_ans = clean_text(final_ans)
        bot_text = f"{reasoning}\nFinal answer: {final_ans}" if reasoning else f"Final answer: {final_ans}"
    else:
        bot_text = clean_text(cleaned)
    if not bot_text:
        return None
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": bot_text},
        ]
    }


def deduplicate_conversations(records: List[Dict]) -> Tuple[List[Dict], int]:
    unique: List[Dict] = []
    seen: set = set()
    dropped = 0
    for rec in records:
        msgs = rec.get("messages", [])
        if not msgs:
            dropped += 1
            continue
        fp = conversation_fingerprint(msgs)
        if fp in seen:
            dropped += 1
            continue
        seen.add(fp)
        unique.append(rec)
    return unique, dropped


def write_jsonl(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def deterministic_split(
    records: List[Dict],
    val_fraction: float = 0.05,
    seed: int = 1337,
) -> Tuple[List[Dict], List[Dict]]:
    items = list(records)
    rng = random.Random(seed)
    rng.shuffle(items)
    if len(items) < 2:
        return items, items[:1]
    n_val = max(1, int(round(len(items) * val_fraction)))
    n_val = min(n_val, len(items) - 1)
    return items[n_val:], items[:n_val]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean, deduplicated dataset for PacifyLuna")
    parser.add_argument("--out_dir", default="data/large_dataset")
    parser.add_argument("--download_dir", default="data/downloads")
    parser.add_argument("--sample_path", default="data/sample_conversations.jsonl")
    parser.add_argument("--val_fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max_dolly", type=int, default=0, help="0 = use all (~15K)")
    parser.add_argument("--max_gsm8k", type=int, default=0, help="0 = use all (~7.5K)")
    parser.add_argument("--skip_gsm8k", action="store_true")
    parser.add_argument("--skip_dolly", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    download_dir = Path(args.download_dir)
    records: List[Dict] = []

    sample_p = Path(args.sample_path)
    if sample_p.exists():
        n_before = len(records)
        with sample_p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and obj.get("messages"):
                        records.append(obj)
                except json.JSONDecodeError:
                    continue
        print(f"[prepare_data] loaded {len(records) - n_before} sample conversations")

    if not args.skip_dolly:
        dolly_file = _download(DOLLY_URL, download_dir / "databricks-dolly-15k.jsonl")
        count = 0
        with dolly_file.open("r", encoding="utf-8") as f:
            for line in f:
                if args.max_dolly > 0 and count >= args.max_dolly:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = format_dolly_record(json.loads(line))
                if rec:
                    records.append(rec)
                    count += 1
        print(f"[prepare_data] loaded {count} Dolly 15K conversations")

    if not args.skip_gsm8k:
        gsm_file = _download(GSM8K_TRAIN_URL, download_dir / "gsm8k_train.jsonl")
        count = 0
        with gsm_file.open("r", encoding="utf-8") as f:
            for line in f:
                if args.max_gsm8k > 0 and count >= args.max_gsm8k:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = format_gsm8k_record(json.loads(line))
                if rec:
                    records.append(rec)
                    count += 1
        print(f"[prepare_data] loaded {count} GSM8K reasoning conversations")

    if not records:
        raise RuntimeError("No records were loaded! Check flags or network access.")

    unique, dropped = deduplicate_conversations(records)
    print(f"[prepare_data] deduplicated: kept {len(unique)} unique (dropped {dropped} duplicates/empty)")

    train_recs, val_recs = deterministic_split(unique, val_fraction=args.val_fraction, seed=args.seed)
    write_jsonl(train_recs, out_dir / "train.jsonl")
    write_jsonl(val_recs, out_dir / "val.jsonl")

    attribution = (
        "Datasets combined in this directory:\n"
        "- Databricks Dolly 15K (CC BY-SA 3.0): https://huggingface.co/datasets/databricks/databricks-dolly-15k\n"
        "- OpenAI GSM8K (MIT License): https://github.com/openai/grade-school-math\n"
        "- PacifyLuna sample_conversations.jsonl\n"
    )
    (out_dir / "ATTRIBUTION.txt").write_text(attribution, encoding="utf-8")
    print(f"[prepare_data] wrote {len(train_recs)} train -> {out_dir / 'train.jsonl'}")
    print(f"[prepare_data] wrote {len(val_recs)} val   -> {out_dir / 'val.jsonl'}")


if __name__ == "__main__":
    main()
