"""Fresh-subprocess benchmark worker invoked by minillm.quantize."""

from __future__ import annotations

import argparse
import json
import resource
import time

import torch

from .config import ModelConfig
from .model import MiniLLM
from .quantize import load_quantized_model
from .utils import load_checkpoint


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--quantized", action="store_true")
    p.add_argument("--prompt_len", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=64)
    args = p.parse_args()

    if args.quantized:
        model, cfg = load_quantized_model(args.checkpoint)
    else:
        ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
        cfg = ModelConfig.from_dict(ckpt["model_config"])
        model = MiniLLM(cfg).cpu().eval()
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

    prompt = torch.randint(0, cfg.vocab_size, (1, min(args.prompt_len, cfg.context_length)), dtype=torch.long)

    # Warmup
    with torch.no_grad():
        _ = model.generate(prompt, max_new_tokens=4, temperature=0.8, top_k=20)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=args.max_new_tokens, temperature=0.8, top_k=20)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    generated = int(out.size(1) - prompt.size(1))

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KB; macOS reports bytes
    import sys
    peak_rss_bytes = int(rss_raw if sys.platform == "darwin" else rss_raw * 1024)

    print(
        json.dumps(
            {
                "peak_rss_bytes": peak_rss_bytes,
                "generated_tokens": generated,
                "tokens_per_sec": round(generated / elapsed, 2),
            }
        )
    )


if __name__ == "__main__":
    main()
