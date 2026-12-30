"""Unit tests for data cleaning, formatting, deduplication, and splitting."""

from minillm.prepare_data import (
    deduplicate_conversations,
    deterministic_split,
    format_dolly_record,
    format_gsm8k_record,
)


def test_dolly_context_formatting():
    rec = format_dolly_record(
        {"instruction": "Summarize this.", "context": "Cats sleep a lot.", "response": "Cats rest often."}
    )
    assert rec is not None
    assert "Context:\nCats sleep a lot." in rec["messages"][0]["content"]
    assert rec["messages"][1]["content"] == "Cats rest often."


def test_gsm8k_strips_calculator_markup():
    rec = format_gsm8k_record(
        {"question": "What is 2+3?", "answer": "Add them <<2+3=5>> to get 5.\n#### 5"}
    )
    assert rec is not None
    ans = rec["messages"][1]["content"]
    assert "<<" not in ans
    assert "Final answer: 5" in ans


def test_deduplication_and_split():
    r1 = {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
    r2 = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    r3 = {"messages": [{"role": "user", "content": "Bye"}, {"role": "assistant", "content": "See you"}]}
    unique, dropped = deduplicate_conversations([r1, r2, r3])
    assert len(unique) == 2
    assert dropped == 1
    tr1, va1 = deterministic_split(unique, val_fraction=0.5, seed=42)
    tr2, va2 = deterministic_split(unique, val_fraction=0.5, seed=42)
    assert tr1 == tr2 and va1 == va2
