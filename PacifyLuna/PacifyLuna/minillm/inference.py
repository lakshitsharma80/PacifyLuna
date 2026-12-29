"""Inference & interactive CLI chat for PacifyLuna / MiniLLM.

Fixes & upgrades from original repo:
1. FIXED KeyError: 'model_config' when loading a saved INT8 quantized checkpoint
   via `load_model_and_tokenizer(..., quantized=True)`.
2. Added `top_p` (nucleus sampling) and `repetition_penalty` to ChatSession
   and CLI (per GitHub Discussion #216652 decoding checklist).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import torch

from .config import ModelConfig
from .model import MiniLLM
from .quantize import load_quantized_model
from .tokenizer import BPETokenizer
from .utils import load_checkpoint, pick_device


class ChatSession:
    """Stateful multi-turn chat wrapper preserving <bos> across truncations."""

    def __init__(
        self,
        model: torch.nn.Module,
        tok: BPETokenizer,
        device: torch.device,
        max_history_tokens: int = 224,
    ) -> None:
        self.model = model
        self.tok = tok
        self.device = device
        self.max_history_tokens = max_history_tokens
        self.history: List[int] = [tok.bos_id]

    def reset(self) -> None:
        self.history = [self.tok.bos_id]

    def _trim_history(self, budget: int) -> None:
        if len(self.history) <= budget:
            return
        # Always preserve leading <bos>
        keep = max(budget - 1, 1)
        self.history = [self.tok.bos_id] + self.history[-keep:]

    def add_user_turn(self, message: str) -> None:
        turn_ids = [self.tok.user_id] + self.tok.encode(message, allow_special=False) + [self.tok.eot_id]
        self.history.extend(turn_ids)
        self._trim_history(self.max_history_tokens)

    @torch.no_grad()
    def generate_reply(
        self,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
    ) -> str:
        self.history.append(self.tok.bot_id)
        ctx_len = getattr(self.model, "cfg", None)
        max_ctx = ctx_len.context_length if ctx_len is not None else 256
        self._trim_history(max(max_ctx - 1, 1))

        idx = torch.tensor([self.history], dtype=torch.long, device=self.device)
        out = self.model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=[self.tok.eot_id, self.tok.eos_id],
        )
        new_ids = out[0, len(self.history) :].tolist()

        # Trim trailing stop token before decoding
        clean_new: List[int] = []
        for tid in new_ids:
            if tid in (self.tok.eot_id, self.tok.eos_id):
                break
            clean_new.append(tid)

        self.history.extend(clean_new)
        self.history.append(self.tok.eot_id)
        self._trim_history(self.max_history_tokens)
        return self.tok.decode(clean_new, skip_special_tokens=True).strip()


def load_model_and_tokenizer(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path | None = None,
    device: str = "auto",
    quantized: bool = False,
) -> Tuple[torch.nn.Module, BPETokenizer, torch.device]:
    ckpt_p = Path(checkpoint_path)
    if tokenizer_path is None:
        tok_p = ckpt_p.parent / "tokenizer.json"
    else:
        tok_p = Path(tokenizer_path)

    tok = BPETokenizer.load(tok_p)

    if quantized:
        target_device = torch.device("cpu")
        model, _ = load_quantized_model(ckpt_p)
        return model, tok, target_device

    target_device = pick_device(device)
    ckpt = load_checkpoint(ckpt_p, map_location=target_device)
    if ckpt.get("is_quantized", False):
        # Automatically load quantized checkpoint on CPU even if flag was omitted
        model, _ = load_quantized_model(ckpt_p)
        return model, tok, torch.device("cpu")

    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = MiniLLM(cfg).to(target_device).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model, tok, target_device


def chat_cli(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path | None = None,
    device: str = "auto",
    quantized: bool = False,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
) -> None:
    model, tok, dev = load_model_and_tokenizer(
        checkpoint_path, tokenizer_path=tokenizer_path, device=device, quantized=quantized
    )
    session = ChatSession(model, tok, dev)
    print(f"Loaded PacifyLuna on {dev} (quantized={quantized}). Type 'reset' or 'exit'.")
    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("exit", "quit"):
            break
        if user_msg.lower() == "reset":
            session.reset()
            print("[conversation reset]")
            continue
        session.add_user_turn(user_msg)
        reply = session.generate_reply(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        print(f"Luna: {reply}")


def main() -> None:
    p = argparse.ArgumentParser(description="Chat with a trained PacifyLuna checkpoint")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--quantized", action="store_true")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--repetition_penalty", type=float, default=1.15)
    args = p.parse_args()

    chat_cli(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        device=args.device,
        quantized=args.quantized,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )


if __name__ == "__main__":
    main()
