from minillm.prepare_data import _dolly_conversation, _gsm8k_conversation, _split_examples


def test_dolly_context_is_included_with_instruction():
    example = _dolly_conversation(
        {
            "instruction": "What is the answer?",
            "context": "The answer is 42.",
            "response": "42",
        }
    )

    assert example == {
        "source": "databricks-dolly-15k",
        "messages": [
            {"role": "user", "content": "What is the answer?\n\nContext:\nThe answer is 42."},
            {"role": "assistant", "content": "42"},
        ]
    }


def test_gsm8k_keeps_reasoning_and_removes_calculator_markup():
    example = _gsm8k_conversation(
        {
            "question": "What is 2 plus 2?",
            "answer": "Add 2 + 2 = <<2+2=4>>4.\n#### 4",
        }
    )

    assert example == {
        "source": "openai-gsm8k",
        "messages": [
            {
                "role": "user",
                "content": "Solve this math problem step by step:\nWhat is 2 plus 2?",
            },
            {"role": "assistant", "content": "Add 2 + 2 = 4.\nFinal answer: 4"},
        ]
    }


def test_train_validation_split_is_deterministic_and_complete():
    examples = [{"id": index} for index in range(20)]

    first_train, first_val = _split_examples(examples, val_fraction=0.2, seed=7)
    second_train, second_val = _split_examples(examples, val_fraction=0.2, seed=7)

    assert first_train == second_train
    assert first_val == second_val
    assert len(first_val) == 4
    assert {item["id"] for item in first_train + first_val} == set(range(20))
    assert not ({item["id"] for item in first_train} & {item["id"] for item in first_val})
