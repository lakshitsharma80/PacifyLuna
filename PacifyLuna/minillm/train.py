"""
train.py
========
The training loop: loads data, builds (or resumes) the model, and runs
AdamW optimization with gradient clipping, periodic validation, a cosine
learning-rate schedule, and checkpoint saving.

Run it from the command line, e.g.:

    python -m minillm.train \
        --train_path data/sample_conversations.jsonl \
        --out_dir checkpoints \
        --max_epochs 10 \
        --batch_size 32

Designed to run both locally (CPU, for quick tests/small data) and on a
Google Colab GPU runtime (for real training) without any code changes -
device selection is automatic (see utils.pick_device).

--------------------------------------------------------------------------
WHY ADAMW?
--------------------------------------------------------------------------
AdamW is an optimizer: a rule for how to update every weight in the network
given its gradient. Plain stochastic gradient descent updates a weight by
`w -= lr * grad`. Adam improves on this by keeping a running estimate of
each weight's gradient mean ("momentum", smooths out noisy updates) and
variance ("adaptive learning rate", so weights with consistently large
gradients take smaller steps and vice versa), which in practice converges
much faster for Transformers. "AdamW" specifically fixes a subtle bug in
the original Adam's weight decay: instead of folding L2 weight decay into
the gradient (where Adam's adaptive scaling then distorts it), AdamW
applies weight decay directly to the weights, decoupled from the gradient
update. We also follow the common convention of *not* weight-decaying
biases or LayerNorm parameters, since decaying those tends to hurt rather
than help (see get_param_groups below).

--------------------------------------------------------------------------
WHY GRADIENT CLIPPING?
--------------------------------------------------------------------------
Occasionally, especially early in training or on an unlucky batch, the
loss landscape can produce a gradient with unusually large magnitude. An
uncapped large gradient can cause a single huge, destabilizing weight
update ("the loss suddenly spikes to NaN"). Gradient clipping rescales the
*entire* gradient vector (preserving its direction) so its overall norm
never exceeds a fixed threshold (grad_clip, default 1.0), capping how much
damage any single bad batch can do.

--------------------------------------------------------------------------
WHY A LEARNING RATE WARMUP + COSINE DECAY SCHEDULE?
--------------------------------------------------------------------------
At the very start of training, the model's weights are random and its
gradient estimates are poor; taking full-sized optimizer steps immediately
can push the model into a bad region it struggles to escape. A short
linear "warmup" ramps the learning rate up from ~0 to its target value over
the first `warmup_steps` steps. After warmup, we decay the learning rate
following a cosine curve down to `min_learning_rate` - starting with larger
steps (fast progress while far from a good solution) and ending with
smaller steps (fine-tuning/convergence near a good solution).
--------------------------------------------------------------------------
"""

import argparse
import math
import os
import time

import torch

from .config import ModelConfig, TrainingConfig, TokenizerConfig
from .tokenizer import BPETokenizer
from .model import MiniLLM
from .dataset import (
    load_raw_texts_for_tokenizer_training, tokenize_file, split_train_val,
    build_train_val_datasets,
)
from .utils import (
    set_seed, pick_device, count_parameters, save_checkpoint, load_checkpoint,
    find_latest_checkpoint, prune_old_checkpoints, AverageMeter,
)


def get_param_groups(model: torch.nn.Module, weight_decay: float):
    """Split parameters into two groups: those that should be weight-decayed
    (2D+ weight matrices: Linear/Embedding weights) and those that shouldn't
    (biases, and 1D LayerNorm scale/shift parameters). This is standard
    practice for training Transformers and noticeably improves results
    versus decaying every parameter uniformly.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def lr_at_step(step: int, cfg: TrainingConfig, total_steps: int) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    if cfg.lr_schedule == "constant":
        return cfg.learning_rate
    # cosine decay from learning_rate down to min_learning_rate over the
    # remaining steps after warmup
    progress = (step - cfg.warmup_steps) / max(1, total_steps - cfg.warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_learning_rate + coeff * (cfg.learning_rate - cfg.min_learning_rate)


@torch.no_grad()
def evaluate(model, loader, device, max_batches: int):
    model.eval()
    meter = AverageMeter()
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        meter.update(loss.item(), n=x.size(0))
    model.train()
    return meter.avg


def prepare_tokenizer(train_cfg: TrainingConfig, tok_cfg: TokenizerConfig, out_dir: str) -> BPETokenizer:
    """Train a fresh tokenizer on the training corpus, or load an existing
    one if out_dir/tokenizer.json already exists (so re-running training
    doesn't silently retrain - and therefore change the ID mapping of - the
    tokenizer out from under an existing checkpoint).
    """
    tok_path = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        print(f"Loading existing tokenizer from {tok_path}")
        return BPETokenizer.load(tok_path)
    print("Training a new BPE tokenizer from the training corpus...")
    texts = load_raw_texts_for_tokenizer_training([train_cfg.train_path])
    tok = BPETokenizer(tok_cfg)
    tok.train(texts, verbose=True)
    tok.save(tok_path)
    print(f"Tokenizer saved to {tok_path}")
    return tok


def main(train_cfg: TrainingConfig, model_cfg: ModelConfig, tok_cfg: TokenizerConfig):
    set_seed(train_cfg.seed)
    device = pick_device(train_cfg.device)
    print(f"Using device: {device}")
    os.makedirs(train_cfg.out_dir, exist_ok=True)

    tok = prepare_tokenizer(train_cfg, tok_cfg, train_cfg.out_dir)
    # The tokenizer is authoritative on vocab size - a training corpus might
    # be too small/repetitive to reach the requested vocab_size (see the
    # "ran out of pairs to merge" case in tokenizer.py), so we keep the
    # model's embedding table in sync with whatever vocabulary actually got
    # learned, rather than silently indexing out of bounds later.
    model_cfg.vocab_size = len(tok)

    # --- Data -------------------------------------------------------------
    if os.path.exists(train_cfg.val_path):
        train_ids = tokenize_file(train_cfg.train_path, tok, train_cfg.data_format)
        val_ids = tokenize_file(train_cfg.val_path, tok, train_cfg.data_format)
    else:
        all_ids = tokenize_file(train_cfg.train_path, tok, train_cfg.data_format)
        train_ids, val_ids = split_train_val(all_ids, train_cfg.val_fraction)
    print(f"train tokens: {len(train_ids):,} | val tokens: {len(val_ids):,}")

    train_ds, val_ds = build_train_val_datasets(
        train_ids, val_ids, model_cfg.context_length, tok.pad_id, seed=train_cfg.seed,
    )
    print(f"train blocks: {len(train_ds)} | val blocks: {len(val_ds)}")
    if len(train_ds) == 0:
        raise ValueError(
            "Training corpus is too small to form even one full context_length "
            "block. Add more data or reduce model_cfg.context_length."
        )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=train_cfg.batch_size, shuffle=True, drop_last=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=train_cfg.batch_size, shuffle=False, drop_last=False,
    )

    # --- Model + optimizer --------------------------------------------------
    model = MiniLLM(model_cfg).to(device)
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    model_cfg.save(os.path.join(train_cfg.out_dir, "model_config.json"))

    optimizer = torch.optim.AdamW(
        get_param_groups(model, train_cfg.weight_decay),
        lr=train_cfg.learning_rate,
        betas=(train_cfg.beta1, train_cfg.beta2),
    )

    start_epoch, start_step, best_val_loss = 0, 0, float("inf")
    if train_cfg.resume:
        ckpt_path = find_latest_checkpoint(train_cfg.out_dir)
        if ckpt_path is not None:
            print(f"Resuming from checkpoint: {ckpt_path}")
            ckpt = load_checkpoint(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state_dict"])
            if ckpt.get("optimizer_state_dict"):
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt.get("epoch", 0)
            start_step = ckpt.get("step", 0)
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            print(f"  resumed at epoch {start_epoch}, step {start_step}, "
                  f"best_val_loss={best_val_loss:.4f}")

    if train_cfg.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    total_steps = train_cfg.max_epochs * max(1, len(train_loader) // train_cfg.grad_accum_steps)
    step = start_step
    loss_meter = AverageMeter()
    t_start = time.time()
    model.train()

    for epoch in range(start_epoch, train_cfg.max_epochs):
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            lr = lr_at_step(step, train_cfg, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = lr

            _, loss = model(x, y)
            loss_to_backprop = loss / train_cfg.grad_accum_steps
            loss_to_backprop.backward()
            loss_meter.update(loss.item(), n=x.size(0))

            if (batch_idx + 1) % train_cfg.grad_accum_steps == 0:
                if train_cfg.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % train_cfg.log_interval == 0:
                    elapsed = time.time() - t_start
                    print(f"epoch {epoch} step {step}/{total_steps} "
                          f"loss {loss_meter.avg:.4f} lr {lr:.2e} "
                          f"({elapsed:.1f}s elapsed)")
                    loss_meter.reset()

                if step % train_cfg.eval_interval == 0:
                    val_loss = evaluate(model, val_loader, device, train_cfg.eval_iters)
                    print(f"  [validation] step {step} val_loss {val_loss:.4f} "
                          f"val_perplexity {math.exp(min(val_loss, 20)):.2f}")
                    is_best = val_loss < best_val_loss
                    best_val_loss = min(val_loss, best_val_loss)
                    if is_best:
                        save_checkpoint(
                            os.path.join(train_cfg.out_dir, "best.pt"),
                            model, optimizer, model_cfg, step, epoch, best_val_loss,
                        )

                if step % train_cfg.save_interval == 0:
                    ckpt_path = os.path.join(train_cfg.out_dir, f"ckpt_step_{step}.pt")
                    save_checkpoint(ckpt_path, model, optimizer, model_cfg, step, epoch, best_val_loss)
                    save_checkpoint(
                        os.path.join(train_cfg.out_dir, "last.pt"),
                        model, optimizer, model_cfg, step, epoch, best_val_loss,
                    )
                    prune_old_checkpoints(train_cfg.out_dir, train_cfg.keep_last_n_checkpoints)

        # end-of-epoch checkpoint, so an interrupted Colab session never
        # loses more than one partial epoch of progress
        save_checkpoint(
            os.path.join(train_cfg.out_dir, "last.pt"),
            model, optimizer, model_cfg, step, epoch + 1, best_val_loss,
        )
        print(f"=== epoch {epoch} complete, checkpoint saved ===")

    print("Training complete.")
    return model, tok


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train MiniLLM from scratch.")
    # Training config overrides
    p.add_argument("--train_path", type=str, default=TrainingConfig.train_path)
    p.add_argument("--val_path", type=str, default=TrainingConfig.val_path)
    p.add_argument("--data_format", type=str, default=TrainingConfig.data_format)
    p.add_argument("--val_fraction", type=float, default=TrainingConfig.val_fraction)
    p.add_argument("--batch_size", type=int, default=TrainingConfig.batch_size)
    p.add_argument("--grad_accum_steps", type=int, default=TrainingConfig.grad_accum_steps)
    p.add_argument("--learning_rate", type=float, default=TrainingConfig.learning_rate)
    p.add_argument("--min_learning_rate", type=float, default=TrainingConfig.min_learning_rate)
    p.add_argument("--weight_decay", type=float, default=TrainingConfig.weight_decay)
    p.add_argument("--grad_clip", type=float, default=TrainingConfig.grad_clip)
    p.add_argument("--max_epochs", type=int, default=TrainingConfig.max_epochs)
    p.add_argument("--warmup_steps", type=int, default=TrainingConfig.warmup_steps)
    p.add_argument("--out_dir", type=str, default=TrainingConfig.out_dir)
    p.add_argument("--eval_interval", type=int, default=TrainingConfig.eval_interval)
    p.add_argument("--eval_iters", type=int, default=TrainingConfig.eval_iters)
    p.add_argument("--log_interval", type=int, default=TrainingConfig.log_interval)
    p.add_argument("--save_interval", type=int, default=TrainingConfig.save_interval)
    p.add_argument("--seed", type=int, default=TrainingConfig.seed)
    p.add_argument("--device", type=str, default=TrainingConfig.device)
    p.add_argument("--compile_model", action="store_true")
    p.add_argument("--no_resume", action="store_true")
    # Model config overrides
    p.add_argument("--vocab_size", type=int, default=ModelConfig.vocab_size)
    p.add_argument("--context_length", type=int, default=ModelConfig.context_length)
    p.add_argument("--n_layer", type=int, default=ModelConfig.n_layer)
    p.add_argument("--n_head", type=int, default=ModelConfig.n_head)
    p.add_argument("--n_embd", type=int, default=ModelConfig.n_embd)
    p.add_argument("--dropout", type=float, default=ModelConfig.dropout)
    return p


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train_cfg = TrainingConfig(
        train_path=args.train_path, val_path=args.val_path, data_format=args.data_format,
        val_fraction=args.val_fraction, batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps, learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate, weight_decay=args.weight_decay,
        grad_clip=args.grad_clip, max_epochs=args.max_epochs, warmup_steps=args.warmup_steps,
        out_dir=args.out_dir, eval_interval=args.eval_interval, eval_iters=args.eval_iters,
        log_interval=args.log_interval, save_interval=args.save_interval, seed=args.seed,
        device=args.device, compile_model=args.compile_model, resume=not args.no_resume,
    )
    model_cfg = ModelConfig(
        vocab_size=args.vocab_size, context_length=args.context_length,
        n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
    )
    tok_cfg = TokenizerConfig(vocab_size=args.vocab_size)
    main(train_cfg, model_cfg, tok_cfg)
