"""
_bench_worker.py
================
Internal helper, invoked as a subprocess by quantize.py's benchmark().

Why a *subprocess*, rather than just measuring memory in-process?
Peak RSS (resident set size - the actual physical RAM a process is using)
only ever grows within one process's lifetime; it never goes back down even
after you delete/garbage-collect large objects. If we loaded both the fp32
and int8 models in the same long-running process (like a Jupyter/Colab
notebook), the second measurement would be contaminated by memory the first
one already allocated. Running each measurement in its own fresh subprocess
gives a clean, honest answer to "how much RAM does *just this* model need to
load and generate text?", including PyTorch's own import/runtime overhead -
which is often substantial (commonly 150-300MB) and must not be left out of
a "does this fit in 2GB" claim.
"""
import argparse
import json
import resource
import sys
import time

import torch

from .config import ModelConfig
from .model import MiniLLM
from .tokenizer import BPETokenizer
from .utils import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--mode", choices=["fp32", "int8"], required=True)
    ap.add_argument("--sample_text", default="Hello there")
    ap.add_argument("--n_generate", type=int, default=20)
    args = ap.parse_args()

    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    cfg = ModelConfig(**ckpt["model_config"])
    model = MiniLLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.mode == "int8":
        from .quantize import quantize_model
        model = quantize_model(model)

    tok = BPETokenizer.load(args.tokenizer)
    ids = torch.tensor([tok.encode(args.sample_text, add_bos=True)], dtype=torch.long)

    t0 = time.time()
    with torch.no_grad():
        model.generate(ids, max_new_tokens=args.n_generate, temperature=0.8, top_k=40)
    elapsed = time.time() - t0

    # ru_maxrss is reported in kilobytes on Linux, bytes on macOS (BSD).
    # Google Colab and virtually all deployment targets for this project are
    # Linux, so we assume KB here and note the platform explicitly.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = raw * 1024 if sys.platform != "darwin" else raw

    print(json.dumps({
        "peak_rss_bytes": peak_rss_bytes,
        "tokens_per_sec": args.n_generate / max(elapsed, 1e-6),
        "platform": sys.platform,
    }))


if __name__ == "__main__":
    main()
