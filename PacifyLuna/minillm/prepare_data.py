"""Download and format public instruction and math-reasoning datasets."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterator
from urllib.request import Request, urlopen


DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/"
    "resolve/main/databricks-dolly-15k.jsonl"
)
GSM8K_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "master/grade_school_math/data/train.jsonl"
)
ATTRIBUTION_TEXT = """\
Training-data sources:

Databricks Dolly 15K
https://huggingface.co/datasets/databricks/databricks-dolly-15k
License: Creative Commons Attribution-ShareAlike 3.0 (CC BY-SA 3.0)

OpenAI GSM8K
https://github.com/openai/grade-school-math
License: MIT

The source field in each generated record identifies its dataset. The sample
conversations are original examples from the MiniLLM project.
"""


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size:
        return

    request = Request(url, headers={"User-Agent": "MiniLLM-dataset-preparer/1.0"})
    descriptor, temporary_name = tempfile.mkstemp(dir=destination.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with urlopen(request, timeout=120) as response, temporary_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        if not temporary_path.stat().st_size:
            raise ValueError(f"Downloaded an empty dataset from {url}")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object in {path} at line {line_number}")
            yield record


def _dolly_conversation(record: dict[str, Any]) -> dict[str, Any] | None:
    instruction = record.get("instruction", "").strip()
    response = record.get("response", "").strip()
    if not instruction or not response:
        return None

    context = record.get("context", "").strip()
    if context:
        instruction = f"{instruction}\n\nContext:\n{context}"
    return {
        "source": "databricks-dolly-15k",
        "messages": [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ]
    }


def _gsm8k_conversation(record: dict[str, Any]) -> dict[str, Any] | None:
    question = record.get("question", "").strip()
    answer = record.get("answer", "").strip()
    if not question or not answer:
        return None

    reasoning, marker, final_answer = answer.partition("####")
    reasoning = re.sub(r"<<[^<>]*>>", "", reasoning).strip()
    if marker and final_answer.strip():
        reasoning = f"{reasoning}\nFinal answer: {final_answer.strip()}"
    return {
        "source": "openai-gsm8k",
        "messages": [
            {
                "role": "user",
                "content": f"Solve this math problem step by step:\n{question}",
            },
            {"role": "assistant", "content": reasoning},
        ]
    }


def _split_examples(
    examples: list[dict[str, Any]], val_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(examples) < 2:
        raise ValueError("At least two examples are required to create train and validation sets.")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1.")

    shuffled = examples.copy()
    random.Random(seed).shuffle(shuffled)
    n_validation = max(1, int(len(shuffled) * val_fraction))
    return shuffled[n_validation:], shuffled[:n_validation]


def _write_jsonl(path: Path, examples: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for example in examples:
            output.write(json.dumps(example, ensure_ascii=False) + "\n")


def _write_attribution(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ATTRIBUTION_TEXT, encoding="utf-8")


def prepare_dataset(
    data_dir: Path,
    output_dir: Path,
    dolly_limit: int | None = None,
    gsm8k_limit: int | None = None,
    val_fraction: float = 0.05,
    seed: int = 1337,
) -> tuple[Path, Path, dict[str, int]]:
    for name, limit in (("dolly_limit", dolly_limit), ("gsm8k_limit", gsm8k_limit)):
        if limit is not None and limit < 1:
            raise ValueError(f"{name} must be positive when specified.")

    cache_dir = data_dir / "downloads"
    dolly_path = cache_dir / "databricks-dolly-15k.jsonl"
    gsm8k_path = cache_dir / "gsm8k-train.jsonl"
    _download(DOLLY_URL, dolly_path)
    _download(GSM8K_URL, gsm8k_path)

    examples: list[dict[str, Any]] = []
    counts = {"sample": 0, "dolly": 0, "gsm8k": 0}

    sample_path = data_dir / "sample_conversations.jsonl"
    if sample_path.is_file():
        for record in _read_jsonl(sample_path):
            if record.get("messages"):
                examples.append(record)
                counts["sample"] += 1

    for index, record in enumerate(_read_jsonl(dolly_path)):
        if dolly_limit is not None and index >= dolly_limit:
            break
        conversation = _dolly_conversation(record)
        if conversation is not None:
            examples.append(conversation)
            counts["dolly"] += 1

    for index, record in enumerate(_read_jsonl(gsm8k_path)):
        if gsm8k_limit is not None and index >= gsm8k_limit:
            break
        conversation = _gsm8k_conversation(record)
        if conversation is not None:
            examples.append(conversation)
            counts["gsm8k"] += 1

    train_examples, val_examples = _split_examples(examples, val_fraction, seed)
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    _write_jsonl(train_path, train_examples)
    _write_jsonl(val_path, val_examples)
    _write_attribution(output_dir / "ATTRIBUTION.txt")
    return train_path, val_path, counts


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare Dolly instruction data and GSM8K math reasoning for MiniLLM."
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/large_dataset"))
    parser.add_argument("--dolly_limit", type=int, default=None, help="Use the first N Dolly rows.")
    parser.add_argument("--gsm8k_limit", type=int, default=None, help="Use the first N GSM8K rows.")
    parser.add_argument("--val_fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train_path, val_path, counts = prepare_dataset(
        args.data_dir,
        args.output_dir,
        dolly_limit=args.dolly_limit,
        gsm8k_limit=args.gsm8k_limit,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    total = sum(counts.values())
    print(
        f"Prepared {total:,} conversations "
        f"(sample={counts['sample']:,}, Dolly={counts['dolly']:,}, "
        f"GSM8K={counts['gsm8k']:,})."
    )
    print(f"Training data: {train_path}")
    print(f"Validation data: {val_path}")
    print(f"Dataset licenses: {train_path.parent / 'ATTRIBUTION.txt'}")


if __name__ == "__main__":
    main()
