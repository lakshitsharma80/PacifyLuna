"""Unit tests for training loop, assistant-only loss masking, and LR schedule."""

from pathlib import Path

from minillm.config import ModelConfig, TrainingConfig
from minillm.dataset import encode_record_with_mask
from minillm.tokenizer import BPETokenizer
from minillm.train import lr_at_step, train


def test_sft_assistant_only_masking():
    tok = BPETokenizer()
    rec = {
        "type": "chat",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ],
    }
    ids, mask = encode_record_with_mask(rec, tok, mode="sft")
    bot_idx = ids.index(tok.bot_id)
    assert all(m == 0 for m in mask[: bot_idx + 1])
    assert all(m == 1 for m in mask[bot_idx + 1 : -1])


def test_lr_warmup_and_cosine_decay():
    lr0 = lr_at_step(0, 100, 1e-3, 1e-4, warmup_steps=10, schedule="cosine")
    lr9 = lr_at_step(9, 100, 1e-3, 1e-4, warmup_steps=10, schedule="cosine")
    lr_end = lr_at_step(100, 100, 1e-3, 1e-4, warmup_steps=10, schedule="cosine")
    assert lr0 < lr9
    assert abs(lr9 - 1e-3) < 1e-6
    assert abs(lr_end - 1e-4) < 1e-6


def test_overfit_sanity_run(tmp_path: Path):
    data_file = tmp_path / "mini.jsonl"
    lines = [
        '{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}',
        '{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}',
    ]
    data_file.write_text("\n".join(lines), encoding="utf-8")

    out_dir = tmp_path / "ckpt"
    m_cfg = ModelConfig(vocab_size=280, context_length=32, n_layer=2, n_head=4, n_embd=64, dropout=0.0)
    t_cfg = TrainingConfig(
        train_path=str(data_file),
        val_path="",
        mode="sft",
        overfit_test=2,
        batch_size=2,
        grad_accum_steps=1,
        max_epochs=3,
        warmup_steps=1,
        eval_interval=1,
        eval_iters=2,
        save_interval=2,
        log_interval=1,
        out_dir=str(out_dir),
        amp="none",
        device="cpu",
        resume=False,
    )
    res = train(m_cfg, t_cfg)
    assert res["global_step"] >= 1
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "loss_history.json").exists()
