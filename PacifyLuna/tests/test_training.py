"""
Tests for minillm.train, minillm.dataset and minillm.utils (checkpointing).

Run with:  pytest tests/test_training.py -v

These tests deliberately use a tiny model/config so they run in a few
seconds on CPU, while still exercising the exact same code path that a real
Colab GPU training run would use.
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from minillm.config import ModelConfig, TrainingConfig, TokenizerConfig
from minillm.tokenizer import BPETokenizer
from minillm.model import MiniLLM
from minillm.dataset import (
    tokenize_file, split_train_val, build_train_val_datasets, TokenBlockDataset,
)
from minillm.utils import (
    save_checkpoint, load_checkpoint, find_latest_checkpoint, set_seed,
)
from minillm.train import main as train_main, get_param_groups, lr_at_step


SAMPLE_JSONL = os.path.join(os.path.dirname(__file__), "..", "data", "sample_conversations.jsonl")


@pytest.fixture
def tiny_tokenizer(tmp_path):
    tok = BPETokenizer(TokenizerConfig(vocab_size=600))
    texts = []
    with open(SAMPLE_JSONL, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            for msg in obj["messages"]:
                texts.append(msg["content"])
    tok.train(texts, verbose=False)
    return tok


# --------------------------------------------------------------------------
# Dataset-level tests
# --------------------------------------------------------------------------

def test_tokenize_file_produces_nonempty_stream(tiny_tokenizer):
    ids = tokenize_file(SAMPLE_JSONL, tiny_tokenizer)
    assert len(ids) > 100
    assert ids[0] == tiny_tokenizer.bos_id


def test_train_val_split_is_disjoint_and_covers_all_tokens(tiny_tokenizer):
    ids = tokenize_file(SAMPLE_JSONL, tiny_tokenizer)
    train_ids, val_ids = split_train_val(ids, 0.2)
    assert len(train_ids) + len(val_ids) == len(ids)
    assert train_ids == ids[:len(train_ids)]
    assert val_ids == ids[len(train_ids):]


def test_token_block_dataset_shapes_and_shift(tiny_tokenizer):
    ids = tokenize_file(SAMPLE_JSONL, tiny_tokenizer)
    ds = TokenBlockDataset(ids, context_length=32, pad_id=tiny_tokenizer.pad_id)
    assert len(ds) > 0
    x, y = ds[0]
    assert x.shape == (32,)
    assert y.shape == (32,)
    # y must be x shifted by one position. Note TokenBlockDataset applies a
    # random starting offset (a cheap augmentation, see dataset.py), so we
    # compare against ds.ids (the post-offset stream) rather than the raw
    # un-offset token list.
    raw = ds.ids[: 32 + 1]
    expected_x = torch.tensor(raw[:-1])
    expected_y = torch.tensor(raw[1:])
    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)
    # and that offset stream must itself be a contiguous subsequence of the
    # original token ids (i.e. the offset only drops a prefix, nothing else)
    assert ids[-len(ds.ids):] == ds.ids


# --------------------------------------------------------------------------
# Optimizer / schedule helpers
# --------------------------------------------------------------------------

def test_lr_schedule_warmup_then_decay():
    cfg = TrainingConfig(learning_rate=1e-3, min_learning_rate=1e-5, warmup_steps=10)
    total_steps = 100
    lr_mid_warmup = lr_at_step(5, cfg, total_steps)
    lr_end_warmup = lr_at_step(9, cfg, total_steps)
    lr_far_after = lr_at_step(99, cfg, total_steps)
    assert lr_mid_warmup < lr_end_warmup  # warmup ramps up
    assert lr_end_warmup <= cfg.learning_rate * 1.01
    assert lr_far_after < lr_end_warmup  # cosine decay brings it back down
    assert lr_far_after >= cfg.min_learning_rate - 1e-9


def test_param_groups_split_decay_correctly():
    cfg = ModelConfig(vocab_size=100, context_length=16, n_layer=1, n_head=1, n_embd=8)
    model = MiniLLM(cfg)
    groups = get_param_groups(model, weight_decay=0.1)
    decay_group = next(g for g in groups if g["weight_decay"] > 0)
    no_decay_group = next(g for g in groups if g["weight_decay"] == 0)
    # every parameter in the decay group should be >=2D (weight matrices);
    # every parameter in the no-decay group should be 1D (biases, LayerNorm)
    assert all(p.dim() >= 2 for p in decay_group["params"])
    assert all(p.dim() == 1 for p in no_decay_group["params"])


# --------------------------------------------------------------------------
# Full (tiny) end-to-end training run
# --------------------------------------------------------------------------

def test_training_runs_without_error_and_loss_decreases(tmp_path):
    """The most important integration test in this project: build a tiny
    model, run a few real optimizer steps on the sample dataset, and verify
    the training loss trends downward - i.e. the model is actually
    learning, not just running without crashing."""
    out_dir = str(tmp_path / "ckpt")
    train_cfg = TrainingConfig(
        train_path=SAMPLE_JSONL, val_path="data/does_not_exist.jsonl",
        batch_size=8, max_epochs=6, warmup_steps=2,
        eval_interval=1000, save_interval=1000,  # avoid saving mid-test; we save explicitly below
        log_interval=1, out_dir=out_dir, device="cpu", resume=False,
        learning_rate=5e-3,
    )
    model_cfg = ModelConfig(vocab_size=600, context_length=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    tok_cfg = TokenizerConfig(vocab_size=600)

    set_seed(0)
    losses = []

    # Re-implement a minimal loop mirroring train.main's inner loop so we can
    # directly capture per-step losses for the assertion below, using the
    # exact same model/data/optimizer construction utilities as train.py.
    from minillm.train import prepare_tokenizer, get_param_groups, lr_at_step
    tok = prepare_tokenizer(train_cfg, tok_cfg, out_dir)
    model_cfg.vocab_size = len(tok)
    all_ids = tokenize_file(train_cfg.train_path, tok)
    train_ids, val_ids = split_train_val(all_ids, 0.1)
    train_ds, val_ds = build_train_val_datasets(train_ids, val_ids, model_cfg.context_length, tok.pad_id, seed=0)
    assert len(train_ds) > 0, "sample dataset too small for this context_length"

    loader = torch.utils.data.DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    model = MiniLLM(model_cfg)
    optimizer = torch.optim.AdamW(get_param_groups(model, train_cfg.weight_decay), lr=train_cfg.learning_rate)

    model.train()
    for epoch in range(train_cfg.max_epochs):
        for x, y in loader:
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            losses.append(loss.item())

    assert len(losses) >= 10
    # compare average of first 3 losses to average of last 3: should improve
    early_avg = sum(losses[:3]) / 3
    late_avg = sum(losses[-3:]) / 3
    assert late_avg < early_avg, f"loss did not decrease: early={early_avg:.3f} late={late_avg:.3f}"
    assert all(torch.isfinite(torch.tensor(l)) for l in losses), "loss became NaN/Inf during training"

    # --- checkpoint save/load/resume test, using the trained model above ---
    ckpt_path = os.path.join(out_dir, "last.pt")
    save_checkpoint(ckpt_path, model, optimizer, model_cfg, step=123, epoch=5, best_val_loss=1.23)
    assert os.path.exists(ckpt_path)

    loaded = load_checkpoint(ckpt_path, map_location="cpu")
    assert loaded["step"] == 123
    assert loaded["epoch"] == 5
    assert abs(loaded["best_val_loss"] - 1.23) < 1e-9

    new_model = MiniLLM(ModelConfig(**loaded["model_config"]))
    new_model.load_state_dict(loaded["model_state_dict"])
    # loaded model must produce bit-identical outputs to the original
    new_model.eval()
    model.eval()
    x_test = train_ds[0][0].unsqueeze(0)
    with torch.no_grad():
        out_orig, _ = model(x_test)
        out_loaded, _ = new_model(x_test)
    assert torch.allclose(out_orig, out_loaded), "loaded checkpoint does not reproduce identical outputs"

    found = find_latest_checkpoint(out_dir)
    assert found == ckpt_path


def test_full_main_function_end_to_end(tmp_path):
    """Runs minillm.train.main() exactly as the CLI entry point would,
    end-to-end, with a tiny config, confirming the full orchestration code
    (not just the hand-rolled loop above) also works without error and
    produces checkpoint files."""
    out_dir = str(tmp_path / "ckpt_full")
    train_cfg = TrainingConfig(
        train_path=SAMPLE_JSONL, val_path="data/does_not_exist.jsonl",
        batch_size=8, max_epochs=2, warmup_steps=1,
        eval_interval=3, save_interval=3, log_interval=1,
        out_dir=out_dir, device="cpu", resume=False,
    )
    model_cfg = ModelConfig(vocab_size=500, context_length=32, n_layer=1, n_head=2, n_embd=32, dropout=0.0)
    tok_cfg = TokenizerConfig(vocab_size=500)

    model, tok = train_main(train_cfg, model_cfg, tok_cfg)

    assert os.path.exists(os.path.join(out_dir, "last.pt"))
    assert os.path.exists(os.path.join(out_dir, "tokenizer.json"))
    assert os.path.exists(os.path.join(out_dir, "model_config.json"))


def test_resume_continues_from_correct_step(tmp_path):
    out_dir = str(tmp_path / "ckpt_resume")
    common = dict(
        train_path=SAMPLE_JSONL, val_path="data/does_not_exist.jsonl",
        batch_size=8, warmup_steps=1, eval_interval=100, save_interval=2,
        log_interval=1, out_dir=out_dir, device="cpu",
    )
    model_cfg = ModelConfig(vocab_size=500, context_length=32, n_layer=1, n_head=2, n_embd=32, dropout=0.0)
    tok_cfg = TokenizerConfig(vocab_size=500)

    train_main(TrainingConfig(max_epochs=1, resume=False, **common), model_cfg, tok_cfg)
    ckpt_after_run1 = load_checkpoint(os.path.join(out_dir, "last.pt"), map_location="cpu")
    step_after_run1 = ckpt_after_run1["step"]

    train_main(TrainingConfig(max_epochs=2, resume=True, **common), model_cfg, tok_cfg)
    ckpt_after_run2 = load_checkpoint(os.path.join(out_dir, "last.pt"), map_location="cpu")

    assert ckpt_after_run2["step"] >= step_after_run1
    assert ckpt_after_run2["epoch"] == 2
