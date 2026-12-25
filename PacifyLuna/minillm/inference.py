"""
inference.py
============
Turns a trained (and optionally quantized) checkpoint into something you can
actually talk to: a command-line chat loop that maintains conversation
history, truncates it to fit the model's context window, and streams
autoregressively generated replies.

--------------------------------------------------------------------------
SAMPLING: TEMPERATURE AND TOP-K
--------------------------------------------------------------------------
At each generation step the model outputs a probability distribution over
every token in the vocabulary (via softmax over its logits - see
model.py). Simply always picking the single highest-probability token
("greedy decoding") produces painfully repetitive, robotic text. Instead we
*sample* from the distribution, with two knobs to control the trade-off
between coherence and creativity:

  temperature: divides the logits before the softmax. temperature=1.0
    leaves the distribution unchanged. temperature < 1.0 sharpens it
    (makes the model more confident/conservative, closer to greedy);
    temperature > 1.0 flattens it (more random/diverse, but risks
    incoherence). A good default for a small conversational model is
    around 0.7-0.9.

  top_k: before sampling, zero out every token except the k most likely
    ones, then renormalize and sample only among those. This prevents the
    (usually large) long tail of very-low-probability tokens from
    occasionally getting unluckily sampled and derailing the sentence,
    while still allowing some randomness among the plausible options.

--------------------------------------------------------------------------
END-OF-TURN TOKEN HANDLING
--------------------------------------------------------------------------
Recall from dataset.py that every assistant turn in training data ends with
the special <eot> ("end of turn") token, and every conversation ends with
<eos>. At generation time we stop producing new tokens for the current
reply as soon as the model generates <eot> (its reply is complete) - we
never show <eot>/<eos>/<user>/<bot> to the person, we just use them
internally to know when to stop and how to format the next turn.

--------------------------------------------------------------------------
CONVERSATION HISTORY AND THE CONTEXT WINDOW
--------------------------------------------------------------------------
Every turn (yours and the model's) gets appended to a running token
sequence, which is what's actually fed back into the model as "context" for
future replies - this is what gives the model something like memory of the
conversation so far. But the model has a hard limit (context_length, 256
tokens) on how much it can see at once. When the full history would exceed
that, we truncate from the *front* (dropping the oldest turns), always
keeping the <bos> token and the most recent turns, so the conversation can
continue indefinitely even though the model's "memory" of early turns
eventually fades.
--------------------------------------------------------------------------
"""

from __future__ import annotations
import argparse
import sys
import time
from typing import List, Optional

import torch

from .config import ModelConfig
from .model import MiniLLM
from .tokenizer import BPETokenizer
from .utils import load_checkpoint, pick_device


class ChatSession:
    """Holds the running token history for one conversation and knows how
    to append turns, truncate to the context window, and generate replies.
    """

    def __init__(self, model: MiniLLM, tok: BPETokenizer, device: torch.device,
                 temperature: float = 0.8, top_k: Optional[int] = 40,
                 max_reply_tokens: int = 100):
        self.model = model
        self.tok = tok
        self.device = device
        self.temperature = temperature
        self.top_k = top_k
        self.max_reply_tokens = max_reply_tokens
        self.history: List[int] = [tok.bos_id]

    def reset(self):
        self.history = [self.tok.bos_id]

    def _truncate_to_context(self):
        """Keep the sequence within the model's context window by dropping
        the oldest tokens (but never the leading <bos>) if needed."""
        limit = self.model.cfg.context_length
        if len(self.history) > limit:
            overflow = len(self.history) - limit
            # keep <bos> + the most recent (limit - 1) tokens
            self.history = [self.history[0]] + self.history[1 + overflow:]

    def add_user_turn(self, text: str):
        self.history.append(self.tok.user_id)
        self.history.extend(self.tok.encode(text))
        self.history.append(self.tok.eot_id)
        self._truncate_to_context()

    def generate_reply(self) -> str:
        """Generate the assistant's reply to whatever is currently at the
        end of self.history, one token at a time, stopping at <eot>."""
        self.history.append(self.tok.bot_id)
        self._truncate_to_context()

        idx = torch.tensor([self.history], dtype=torch.long, device=self.device)
        reply_ids: List[int] = []
        self.model.eval()
        with torch.no_grad():
            for _ in range(self.max_reply_tokens):
                idx_cond = idx[:, -self.model.cfg.context_length:]
                logits, _ = self.model(idx_cond)
                logits = logits[:, -1, :] / max(self.temperature, 1e-6)
                if self.top_k is not None:
                    v, _ = torch.topk(logits, min(self.top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
                next_id_val = next_id.item()
                if next_id_val in (self.tok.eot_id, self.tok.eos_id):
                    break
                reply_ids.append(next_id_val)
                idx = torch.cat([idx, next_id], dim=1)

        self.history.extend(reply_ids)
        self.history.append(self.tok.eot_id)
        self._truncate_to_context()
        return self.tok.decode(reply_ids, skip_special_tokens=True).strip()


def load_model_and_tokenizer(checkpoint_path: str, tokenizer_path: str, device: torch.device,
                              quantized: bool = False):
    ckpt = load_checkpoint(checkpoint_path, map_location=device)
    cfg = ModelConfig(**ckpt["model_config"])
    model = MiniLLM(cfg)
    if quantized:
        from .quantize import quantize_model
        model.load_state_dict(ckpt["model_state_dict"])
        model = quantize_model(model)
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
    model.eval()
    tok = BPETokenizer.load(tokenizer_path)
    return model, tok


def chat_cli():
    ap = argparse.ArgumentParser(description="Chat with a trained MiniLLM model from the terminal.")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to a .pt checkpoint (e.g. checkpoints/best.pt)")
    ap.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer.json")
    ap.add_argument("--quantized", action="store_true", help="Treat --checkpoint as an INT8-quantized state dict")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--max_reply_tokens", type=int, default=100)
    args = ap.parse_args()

    device = pick_device(args.device) if not args.quantized else torch.device("cpu")
    print(f"Loading model on {device} ...")
    model, tok = load_model_and_tokenizer(args.checkpoint, args.tokenizer, device, args.quantized)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded MiniLLM ({n_params/1e6:.2f}M parameters). Type 'exit' to quit, 'reset' to clear history.\n")

    session = ChatSession(model, tok, device, temperature=args.temperature,
                           top_k=args.top_k, max_reply_tokens=args.max_reply_tokens)

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not user_text:
            continue
        if user_text.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user_text.lower() == "reset":
            session.reset()
            print("(conversation history cleared)")
            continue

        session.add_user_turn(user_text)
        t0 = time.time()
        reply = session.generate_reply()
        elapsed = time.time() - t0
        print(f"MiniLLM: {reply}")
        print(f"  ({elapsed:.2f}s)")


if __name__ == "__main__":
    chat_cli()
