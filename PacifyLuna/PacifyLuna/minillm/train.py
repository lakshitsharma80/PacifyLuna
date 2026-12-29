"""Training loop for PacifyLuna / MiniLLM — optimized for Google Colab T4 GPU.

Implements every concrete recommendation from GitHub Discussion #216652:
1. Overfit sanity test (--overfit_test 20): confirm pipeline learns before full run.
2. Logs BOTH train loss & validation loss, tracks tokens_seen, and automatically
   keeps the checkpoint with the BEST validation loss (best.pt), not the final one.
3. Early stopping & overfitting detector (--patience, --min_delta): stops and
   warns if validation loss climbs while training loss keeps dropping.
4. Two-stage training support:
   - Stage 1 (--mode pretrain): next-token prediction on all tokens.
   - Stage 2 (--mode sft --init_from ...): assistant-only loss masking on <bot>..<eot>.
5. Mixed precision (AMP FP16 on T4, BF16 on Ampere+) + gradient accumulation.
6. Linear warmup + cosine LR decay (--lr_schedule cosine|constant).
7. Frequent atomic checkpoints + Google Drive safe auto-resume.
8. Saves loss_history.json and plots loss_curve.png automatically.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from .config import ModelConfig, TokenizerConfig, TrainingConfig
from .dataset import (
    build_train_val_datasets,
    load_raw_texts_for_tokenizer_training,
)
from .model import MiniLLM
from .tokenizer import BPETokenizer
from .utils import (
    AverageMeter,
    count_parameters,
    find_latest_checkpoint,
    load_checkpoint,
    pick_device,
    prune_old_checkpoints,
    resolve_amp_dtype,
    save_checkpoint,
    set_seed,
)


def get_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
) -> List[Dict]:
    """Apply weight decay to 2D+ matrices only; exclude biases and LayerNorms."""
    decay, no_decay = [], []
    seen = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def lr_at_step(
    step: int,
    max_steps: int,
    learning_rate: float,
    min_learning_rate: float,
    warmup_steps: int,
    schedule: str = "cosine",
) -> float:
    """Linear warmup followed by cosine decay (or constant)."""
    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * float(step + 1) / float(warmup_steps)
    if schedule == "constant" or max_steps <= warmup_steps:
        return learning_rate
    progress = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + cosine * (learning_rate - min_learning_rate)


def prepare_tokenizer(
    train_path: str | Path,
    tok_path: Path,
    vocab_size: int,
    deduplicate: bool = True,
    verbose: bool = True,
) -> BPETokenizer:
    """Load existing tokenizer or train a fresh byte-level BPE tokenizer."""
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
        if verbose:
            print(f"[tokenizer] loaded existing tokenizer from {tok_path} (vocab={len(tok)})")
        return tok
    if verbose:
        print(f"[tokenizer] training new tokenizer (target vocab={vocab_size})...")
    tok = BPETokenizer()
    texts = load_raw_texts_for_tokenizer_training(train_path, deduplicate=deduplicate)
    tok.train(texts, vocab_size=vocab_size, verbose=verbose)
    tok.save(tok_path)
    if verbose:
        print(f"[tokenizer] saved tokenizer to {tok_path} (vocab={len(tok)})")
    return tok


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    eval_iters: int,
) -> float:
    """Compute average cross-entropy loss over up to eval_iters batches."""
    was_training = model.training
    model.eval()
    losses: List[float] = []
    it = iter(loader)
    for _ in range(eval_iters):
        try:
            xb, yb = next(it)
        except StopIteration:
            break
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None,
        ):
            _, loss = model(xb, yb)
        if loss is not None and torch.isfinite(loss):
            losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / max(len(losses), 1)


def save_loss_curve_plot(
    history: List[Dict],
    out_path: Path,
    title: str = "PacifyLuna Training Curve",
) -> None:
    """Save train vs validation loss curve PNG (best-effort; skips if matplotlib missing)."""
    if not history:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    steps = [h["step"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]

    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, train_losses, label="Train Loss", linewidth=2)
    plt.plot(steps, val_losses, label="Validation Loss", linewidth=2)
    best_idx = min(range(len(val_losses)), key=lambda i: val_losses[i])
    plt.scatter(
        [steps[best_idx]],
        [val_losses[best_idx]],
        color="green",
        zorder=5,
        label=f"Best Val ({val_losses[best_idx]:.3f} @ step {steps[best_idx]})",
    )
    plt.xlabel("Optimizer Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def _detect_overfitting(history: List[Dict]) -> Optional[str]:
    """Return warning message if val_loss rises while train_loss falls."""
    if len(history) < 3:
        return None
    prev = history[-2]
    curr = history[-1]
    if curr["train_loss"] < prev["train_loss"] - 0.01 and curr["val_loss"] > prev["val_loss"] + 0.02:
        return (
            f"OVERFITTING WARNING: train_loss dropped ({prev['train_loss']:.4f} -> {curr['train_loss']:.4f}) "
            f"while val_loss climbed ({prev['val_loss']:.4f} -> {curr['val_loss']:.4f})! "
            f"Keep best.pt, not last.pt."
        )
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train PacifyLuna / MiniLLM (Colab T4 optimized)")
    # Data
    p.add_argument("--train_path", default="data/large_dataset/train.jsonl")
    p.add_argument("--val_path", default="data/large_dataset/val.jsonl")
    p.add_argument("--data_format", default="auto", choices=["auto", "chat", "text"])
    p.add_argument("--val_fraction", type=float, default=0.05)
    p.add_argument("--no_deduplicate", action="store_true")
    p.add_argument("--mode", default="sft", choices=["pretrain", "sft"])
    p.add_argument("--overfit_test", type=int, default=0, help="Run memorization sanity test on first N convs")

    # Model
    p.add_argument("--vocab_size", type=int, default=8000)
    p.add_argument("--context_length", type=int, default=256)
    p.add_argument("--n_layer", type=int, default=8)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--n_embd", type=int, default=320)
    p.add_argument("--ff_mult", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--tie_weights", action="store_true")

    # Optimization
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum_steps", type=int, default=2)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--min_learning_rate", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--max_epochs", type=int, default=5)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--lr_schedule", default="cosine", choices=["cosine", "constant"])
    p.add_argument("--patience", type=int, default=5, help="Early-stopping eval checks (0=disabled)")
    p.add_argument("--min_delta", type=float, default=0.002)

    # Hardware & precision
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="auto", choices=["auto", "fp16", "bf16", "none"])
    p.add_argument("--compile_model", action="store_true")
    p.add_argument("--num_workers", type=int, default=0)

    # Checkpointing & logging
    p.add_argument("--out_dir", default="checkpoints")
    p.add_argument("--tokenizer_path", default="")
    p.add_argument("--init_from", default="", help="Optional pretrained checkpoint (best.pt) for SFT")
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_iters", type=int, default=40)
    p.add_argument("--log_interval", type=int, default=20)
    p.add_argument("--save_interval", type=int, default=100)
    p.add_argument("--keep_last_n_checkpoints", type=int, default=3)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--plot_path", default="")
    return p


def train(
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
) -> Dict:
    """Programmatic training entry point (reusable from CLI, notebooks, and tests)."""
    set_seed(train_cfg.seed)
    device = pick_device(train_cfg.device)
    amp_dtype, use_scaler = resolve_amp_dtype(train_cfg.amp, device)

    out_dir = Path(train_cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = Path(train_cfg.tokenizer_path) if train_cfg.tokenizer_path else (out_dir / "tokenizer.json")
    plot_path = Path(train_cfg.plot_path) if train_cfg.plot_path else (out_dir / "loss_curve.png")

    print("=" * 68)
    print(f"[PacifyLuna] mode={train_cfg.mode} | device={device} | amp={amp_dtype} | overfit_test={train_cfg.overfit_test}")
    print("=" * 68)

    tok = prepare_tokenizer(
        train_path=train_cfg.train_path,
        tok_path=tok_path,
        vocab_size=model_cfg.vocab_size,
        deduplicate=train_cfg.deduplicate,
        verbose=True,
    )
    model_cfg.vocab_size = len(tok)
    model_cfg.save(out_dir / "model_config.json")
    train_cfg.save(out_dir / "train_config.json")

    train_ds, val_ds, ds_stats = build_train_val_datasets(
        train_path=train_cfg.train_path,
        val_path=train_cfg.val_path,
        tok=tok,
        context_length=model_cfg.context_length,
        data_format=train_cfg.data_format,
        val_fraction=train_cfg.val_fraction,
        mode=train_cfg.mode,
        deduplicate=train_cfg.deduplicate,
        overfit_test=train_cfg.overfit_test,
        seed=train_cfg.seed,
    )

    if len(train_ds) == 0:
        raise ValueError("Training dataset produced 0 blocks! Check your data file and context_length.")

    print(
        f"[data] train: {ds_stats['train']['num_records']} convs, "
        f"{ds_stats['train']['total_tokens']:,} total tokens, "
        f"{ds_stats['train']['supervised_tokens']:,} supervised tokens, "
        f"{len(train_ds)} blocks"
    )
    print(
        f"[data] val:   {ds_stats['val']['num_records']} convs, "
        f"{ds_stats['val']['total_tokens']:,} total tokens, "
        f"{len(val_ds)} blocks"
    )

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=min(train_cfg.batch_size, len(train_ds)),
        shuffle=True,
        num_workers=train_cfg.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(train_cfg.batch_size, len(val_ds)),
        shuffle=False,
        num_workers=train_cfg.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    # Model initialization
    model = MiniLLM(model_cfg).to(device)
    param_count = count_parameters(model)
    print(f"[model] MiniLLM parameters: {param_count:,} | context={model_cfg.context_length} | vocab={model_cfg.vocab_size}")

    # Optional Stage-2 initialization from Stage-1 pretrained checkpoint
    if train_cfg.init_from:
        init_p = Path(train_cfg.init_from)
        if not init_p.exists():
            raise FileNotFoundError(f"--init_from checkpoint not found: {init_p}")
        init_ckpt = load_checkpoint(init_p, map_location=device)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        print(f"[model] initialized weights from {init_p} (best_val={init_ckpt.get('best_val_loss')})")

    param_groups = get_param_groups(model, weight_decay=train_cfg.weight_decay)
    use_fused = device.type == "cuda" and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=train_cfg.learning_rate,
        betas=(train_cfg.beta1, train_cfg.beta2),
        fused=use_fused,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Resume state
    start_epoch = 0
    global_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    bad_evals = 0
    history: List[Dict] = []

    if train_cfg.resume and not train_cfg.init_from:
        latest = find_latest_checkpoint(out_dir)
        if latest is not None:
            print(f"[resume] loading checkpoint {latest}")
            ckpt = load_checkpoint(latest, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scaler_state_dict" in ckpt and use_scaler:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            global_step = int(ckpt.get("global_step", 0))
            start_epoch = int(ckpt.get("epoch", 0))
            tokens_seen = int(ckpt.get("tokens_seen", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            history = list(ckpt.get("loss_history", []))
            print(
                f"[resume] resumed at epoch={start_epoch} step={global_step} "
                f"tokens_seen={tokens_seen:,} best_val={best_val_loss:.4f}"
            )

    if train_cfg.compile_model and hasattr(torch, "compile"):
        print("[model] compiling with torch.compile()...")
        model = torch.compile(model)

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(train_cfg.grad_accum_steps, 1)))
    total_opt_steps = train_cfg.max_steps if train_cfg.max_steps > 0 else steps_per_epoch * train_cfg.max_epochs
    print(
        f"[schedule] steps/epoch={steps_per_epoch} | total_steps={total_opt_steps} "
        f"| eff_batch={train_cfg.batch_size * train_cfg.grad_accum_steps} seqs "
        f"| warmup={train_cfg.warmup_steps} | lr={train_cfg.learning_rate}->{train_cfg.min_learning_rate}"
    )

    def _save_state(path: Path, epoch_idx: int) -> None:
        payload = {
            "model_config": model_cfg.to_dict(),
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "epoch": epoch_idx,
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "best_val_loss": best_val_loss,
            "loss_history": history,
            "mode": train_cfg.mode,
            "is_quantized": False,
        }
        save_checkpoint(payload, path)

    stop_training = False
    meter = AverageMeter()
    t0 = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, train_cfg.max_epochs):
        if stop_training:
            break
        num_batches = len(train_loader)
        accum_count = 0

        for batch_idx, (xb, yb) in enumerate(train_loader):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            # Determine exact divisor for the final potentially smaller accumulation window
            remaining_batches = num_batches - batch_idx
            is_accum_boundary = (
                ((accum_count + 1) == train_cfg.grad_accum_steps)
                or (remaining_batches == 1)
            )
            scale_div = float(min(train_cfg.grad_accum_steps, accum_count + remaining_batches))

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                _, loss = model(xb, yb)
                loss_scaled = loss / scale_div

            scaler.scale(loss_scaled).backward()
            meter.update(float(loss.item()))
            tokens_seen += int((yb != -100).sum().item())
            accum_count += 1

            if is_accum_boundary:
                current_lr = lr_at_step(
                    step=global_step,
                    max_steps=total_opt_steps,
                    learning_rate=train_cfg.learning_rate,
                    min_learning_rate=train_cfg.min_learning_rate,
                    warmup_steps=train_cfg.warmup_steps,
                    schedule=train_cfg.lr_schedule,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                if train_cfg.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                accum_count = 0

                if global_step % train_cfg.log_interval == 0 or global_step == 1:
                    elapsed = max(time.time() - t0, 1e-6)
                    tok_per_s = tokens_seen / elapsed
                    print(
                        f"ep {epoch+1}/{train_cfg.max_epochs} | step {global_step}/{total_opt_steps} "
                        f"| train_loss {meter.avg:.4f} | lr {current_lr:.2e} "
                        f"| tokens {tokens_seen:,} ({tok_per_s:,.0f}/s)"
                    )

                should_eval = (
                    (global_step % train_cfg.eval_interval == 0)
                    or (global_step == total_opt_steps)
                )
                if should_eval:
                    train_avg = meter.avg
                    meter.reset()
                    val_loss = estimate_loss(
                        raw_model, val_loader, device, amp_dtype, train_cfg.eval_iters
                    )
                    entry = {
                        "epoch": epoch + 1,
                        "step": global_step,
                        "tokens_seen": tokens_seen,
                        "train_loss": round(train_avg, 5),
                        "val_loss": round(val_loss, 5),
                        "lr": current_lr,
                    }
                    history.append(entry)
                    (out_dir / "loss_history.json").write_text(
                        json.dumps(history, indent=2), encoding="utf-8"
                    )
                    save_loss_curve_plot(
                        history,
                        plot_path,
                        title=f"PacifyLuna ({train_cfg.mode.upper()}) — Train vs Val Loss",
                    )

                    improved = val_loss < (best_val_loss - train_cfg.min_delta)
                    if improved:
                        best_val_loss = val_loss
                        bad_evals = 0
                        _save_state(out_dir / "best.pt", epoch)
                        print(f"[eval] step {global_step} | train={train_avg:.4f} | val={val_loss:.4f} * NEW BEST -> best.pt")
                    else:
                        bad_evals += 1
                        print(f"[eval] step {global_step} | train={train_avg:.4f} | val={val_loss:.4f} (no improve {bad_evals}/{train_cfg.patience})")

                    warning = _detect_overfitting(history)
                    if warning:
                        print(f"[WARN] {warning}")

                    if train_cfg.patience > 0 and train_cfg.overfit_test == 0 and bad_evals >= train_cfg.patience:
                        print(
                            f"[early_stop] validation loss stopped improving for {bad_evals} evals. "
                            f"Stopping early! Best checkpoint: {out_dir / 'best.pt'} (val={best_val_loss:.4f})"
                        )
                        stop_training = True
                        break

                if global_step % train_cfg.save_interval == 0:
                    _save_state(out_dir / "last.pt", epoch)
                    _save_state(out_dir / f"ckpt_step_{global_step}.pt", epoch)
                    prune_old_checkpoints(out_dir, train_cfg.keep_last_n_checkpoints)

                if train_cfg.max_steps > 0 and global_step >= train_cfg.max_steps:
                    stop_training = True
                    break

        # Always save last.pt at end of every epoch
        _save_state(out_dir / "last.pt", epoch + 1)

    if not (out_dir / "best.pt").exists():
        _save_state(out_dir / "best.pt", train_cfg.max_epochs)

    print("=" * 68)
    print(f"[done] finished at step={global_step} | tokens_seen={tokens_seen:,} | best_val_loss={best_val_loss:.4f}")
    print(f"[done] best checkpoint: {out_dir / 'best.pt'}")
    print(f"[done] loss curve plot: {plot_path}")
    print("=" * 68)
    return {
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "history": history,
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    model_cfg = ModelConfig(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        ff_mult=args.ff_mult,
        dropout=args.dropout,
        tie_weights=args.tie_weights,
    )
    train_cfg = TrainingConfig(
        train_path=args.train_path,
        val_path=args.val_path,
        data_format=args.data_format,
        val_fraction=args.val_fraction,
        deduplicate=not args.no_deduplicate,
        mode=args.mode,
        overfit_test=args.overfit_test,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip=args.grad_clip,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        lr_schedule=args.lr_schedule,
        patience=args.patience,
        min_delta=args.min_delta,
        device=args.device,
        amp=args.amp,
        compile_model=args.compile_model,
        num_workers=args.num_workers,
        out_dir=args.out_dir,
        tokenizer_path=args.tokenizer_path,
        init_from=args.init_from,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        keep_last_n_checkpoints=args.keep_last_n_checkpoints,
        resume=not args.no_resume,
        seed=args.seed,
        plot_path=args.plot_path,
    )
    train(model_cfg, train_cfg)


if __name__ == "__main__":
    main()
