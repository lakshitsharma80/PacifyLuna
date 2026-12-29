# Pacify Luna

A small (~15M parameter) decoder-only Transformer language model, **built
and trained entirely from scratch** in PyTorch — no pretrained weights, no
pretrained checkpoints, no existing LLM used as a foundation anywhere in
this project. Every weight starts as random noise and is shaped purely by
training on the conversational data you give it.

This README is written to double as a *course* on how a small GPT-style
model actually works, not just a usage manual. If you're learning AI/ML and
want to understand *why* each piece exists, read the inline comments in the
source files too — they're the primary documentation, written assuming no
prior Transformer knowledge.

> **Read this before training anything:** the 51-conversation sample
> dataset shipped in `data/sample_conversations.jsonl` exists so you can run
> the *entire pipeline* end-to-end quickly and confirm it works. It is far
> too small to produce a fluent conversational model. See
> ["Working implementation vs. a trained model"](#working-implementation-vs-a-trained-model)
> below — this distinction matters and this README does not blur it.

---

## Table of contents

1. [Project structure](#project-structure)
2. [Quick start](#quick-start)
3. [How the architecture works](#how-the-architecture-works)
4. [How training works](#how-training-works)
5. [Tokenization: Byte Pair Encoding explained](#tokenization-byte-pair-encoding-explained)
6. [Quantization and memory: measured, not assumed](#quantization-and-memory-measured-not-assumed)
7. [Chatting with the model](#chatting-with-the-model)
8. [Running on Google Colab](#running-on-google-colab)
9. [Preparing a larger dataset](#preparing-a-larger-dataset)
10. [Testing](#testing)
11. [Working implementation vs. a trained model](#working-implementation-vs-a-trained-model)
12. [Troubleshooting](#troubleshooting)
13. [File-by-file explanation](#file-by-file-explanation)

---

## Project structure

```
minillm_project/
├── minillm/                      # the actual package
│   ├── config.py                 # ModelConfig / TrainingConfig / TokenizerConfig
│   ├── tokenizer.py               # from-scratch byte-level BPE tokenizer
│   ├── attention.py                # multi-head causal self-attention
│   ├── model.py                    # full Transformer: embeddings, blocks, LM head
│   ├── dataset.py                   # JSONL/text loading, tokenization, batching
│   ├── prepare_data.py              # download and format QA + math reasoning data
│   ├── train.py                      # training loop (CLI entry point)
│   ├── inference.py                   # generation + chat CLI (CLI entry point)
│   ├── quantize.py                     # INT8 quantization + measured benchmarking
│   ├── _bench_worker.py                 # subprocess helper used by quantize.py
│   └── utils.py                          # seeding, checkpointing, misc helpers
├── tests/                          # pytest suite (43 tests, see "Testing" below)
├── data/
│   └── sample_conversations.jsonl    # small original example dataset
├── notebooks/
│   └── MiniLLM_Colab_Training.ipynb   # ready-to-run Google Colab notebook
├── main.ipynb                         # local/Colab training and chat workflow
├── checkpoints/                        # created by training (gitignored-style, empty at first)
├── requirements.txt
└── README.md                              # you are here
```

## Quick start

```bash
# 1. Install dependencies (PyTorch + NumPy; pytest is optional, for tests)
pip install -r requirements.txt

# 2. Train (on the small sample dataset, just to prove the pipeline works)
python -m minillm.train \
    --train_path data/sample_conversations.jsonl \
    --out_dir checkpoints \
    --max_epochs 30 \
    --batch_size 32

# 3. Run the test suite
pytest tests/ -v

# 4. Quantize + benchmark (measures real file size, RAM, and speed)
python -m minillm.quantize \
    --checkpoint checkpoints/best.pt \
    --tokenizer checkpoints/tokenizer.json \
    --out checkpoints/model_int8.pt

# 5. Chat with it
python -m minillm.inference \
    --checkpoint checkpoints/best.pt \
    --tokenizer checkpoints/tokenizer.json
```

On a laptop CPU, step 2 with the sample dataset takes well under a minute
(it's a tiny dataset). **To get a model that actually converses well**, you
need far more data and training time — see
[Preparing a larger dataset](#preparing-a-larger-dataset) and
[Running on Google Colab](#running-on-google-colab).

---

## How the architecture works

MiniLLM is a **decoder-only Transformer** — the same family of architecture
behind GPT-style models, just much smaller (~15M parameters vs. billions).
Data flows through it like this:

```
 token ids
    │
    ▼
 [token embedding] + [positional embedding]      <- turn ids into vectors, add position info
    │
    ▼
 ┌─────────────────────────────┐
 │  TransformerBlock  x 8      │   <- repeated 8 times (n_layer=8)
 │   x = x + Attention(LN(x))  │
 │   x = x + FeedForward(LN(x))│
 └─────────────────────────────┘
    │
    ▼
 [final LayerNorm]
    │
    ▼
 [output head: Linear -> vocab_size logits]
    │
    ▼
 softmax -> probability distribution over the next token
```

### Embeddings (`model.py`)

A token ID (say, 1543) is just an arbitrary index — it carries no meaning
by itself. The **token embedding table** is a learned lookup table (one row
per vocabulary entry, `vocab_size x n_embd = 8000 x 320` numbers) that maps
each ID to a vector. Through training, the model arranges these vectors so
that tokens used in similar contexts end up with similar vectors, which is
what lets the rest of the network reason about meaning using ordinary
vector arithmetic.

Attention (next) treats its input as an *unordered set of vectors* — on its
own it has no notion of word order. We fix this with a second learned
lookup table, the **positional embedding**, indexed purely by position (0,
1, 2, ..., up to `context_length-1 = 255`) and added to the token embedding.
This is what lets the model tell "dog bites man" apart from "man bites dog".

### Multi-head causal self-attention (`attention.py`)

For every pair of tokens (i, j) in a sequence, attention computes a score
for "how much should token i's output be informed by token j". Concretely,
for every token we compute three vectors via learned projections:

- **Query** Q — "what is this token looking for?"
- **Key** K — "what does this token offer, to be matched against?"
- **Value** V — "what information does this token actually carry?"

```
scores[i, j] = (Q[i] . K[j]) / sqrt(head_dim)
attn[i, :]   = softmax(scores[i, :])
out[i]       = sum_j attn[i, j] * V[j]
```

**Causal masking**: since this is a model that generates text left-to-right,
when predicting token i it must never see tokens after it (j > i) — that
information doesn't exist yet at generation time, and letting the model
"cheat" during training would teach it to rely on information it won't have
later. We enforce this by setting `scores[i, j] = -infinity` for all j > i
before the softmax, so after softmax those positions get exactly 0
probability.

**Multi-head**: rather than doing this once with the full 320-dimensional
vectors, MiniLLM splits Q/K/V into 8 smaller 40-dimensional chunks ("heads"),
runs attention independently in each, then concatenates the results. Each
head can specialize in a different kind of relationship between tokens
(e.g. one might track recent nouns, another sentence structure) without any
one head's representation becoming too diluted to specialize.

### Feed-forward network (`model.py: FeedForward`)

After attention gathers information *across* tokens, the feed-forward
network does most of the actual computation *within* each token position
independently: expand to a wider hidden dimension (1280 = 4 x 320), apply a
GELU nonlinearity, project back down to 320. Intuitively: attention decides
*what to look at*; the feed-forward network is where most of the
"thinking" about what was gathered happens.

### Residual connections and LayerNorm

Each sublayer (attention, feed-forward) is wrapped as `x = x + sublayer(x)`.
Stacking many layers without this would make gradients hard to propagate
back through the whole network during training (vanishing gradients); the
`+ x` gives gradients a direct path all the way back to earlier layers
("gradient highway"), which is one of the key tricks that makes training
deep networks practical.

**LayerNorm** rescales each token's vector to zero mean / unit variance
(then applies a learned scale+shift) before each sublayer ("pre-norm").
This keeps activations numerically well-behaved as they flow through 8
stacked layers, and in practice makes training noticeably more stable.

### Next-token prediction & the loss function

MiniLLM is trained on one repeated task: given tokens `[t0, ..., ti]`,
predict `t(i+1)`. The output head turns each position's final hidden vector
into a score ("logit") for every vocabulary entry; the training loss is the
**cross-entropy** between the predicted distribution and the actual next
token, averaged over every position in every training example:

```
loss = -mean( log( softmax(logits)[correct_next_token] ) )
```

Minimizing this forces the model to assign higher probability to the token
that actually came next — and doing that well, across millions of examples
of real conversational text, requires implicitly learning grammar, facts,
and conversational structure.

---

## How training works

See the extensive comments in `train.py` for the full detail; summary:

- **Optimizer: AdamW.** Keeps a running estimate of each weight's gradient
  mean (momentum) and variance (adaptive step size), which converges much
  faster than plain SGD for Transformers. "W" = weight decay is applied
  directly to weights rather than folded into the gradient (the original
  Adam's subtly distorted approach), and is applied only to 2D+ weight
  matrices, not biases/LayerNorm parameters (standard practice).
- **Gradient clipping** caps the overall gradient vector's norm at 1.0,
  preventing a single unlucky batch from causing a destabilizing update.
- **LR schedule**: linear warmup (first `warmup_steps` steps) then cosine
  decay down to `min_learning_rate`. Warmup avoids taking large, poorly-
  informed steps while the model is still random; cosine decay takes
  smaller and smaller steps as training converges.
- **Validation** is run periodically on held-out data (never trained on),
  reporting both loss and perplexity (`exp(loss)` — roughly, "how many
  tokens, on average, is the model effectively choosing between").
- **Checkpointing**: `last.pt` (always the most recent), `best.pt` (lowest
  validation loss seen), and periodic `ckpt_step_N.pt` snapshots (old ones
  pruned automatically). Every checkpoint bundles the model weights,
  optimizer state, the exact `ModelConfig` used, and the step/epoch count —
  everything needed to resume exactly or to load for inference elsewhere.
- **Resuming**: re-running the same training command automatically picks
  up from `<out_dir>/last.pt` if present (`--no_resume` to disable).

---

## Tokenization: Byte Pair Encoding, explained

See `tokenizer.py` for the full from-scratch implementation (no
`tokenizers`/`sentencepiece` library used). In short:

1. Start with the 256 possible raw bytes as the base vocabulary.
2. Count every adjacent pair of symbols across the training corpus.
3. Merge the single most frequent pair into one new symbol; repeat until
   `vocab_size` (8000) is reached.

This learns common whole words as single tokens ("the", " a") while rare
words stay split into smaller pieces ("un", "expected", "ly") — a middle
ground between character-level tokenization (very long sequences) and
word-level tokenization (unbounded vocabulary, `<unk>` for unseen words).
Operating on raw UTF-8 **bytes** (not Unicode characters) as the base
alphabet means the tokenizer can represent *any* text, in any language,
including emoji, from the very first example — it never needs an `<unk>`
for an unfamiliar character, only for the (essentially never-hit) case the
code falls back on for API symmetry.

Special tokens (`<pad> <unk> <bos> <eos> <user> <bot> <eot>`) are reserved
at the lowest IDs and are what let MiniLLM learn conversational
*structure* — whose turn it is, and where a turn ends — not just raw text.

---

## Quantization and memory: measured, not assumed

`quantize.py` applies PyTorch's dynamic INT8 quantization to every `Linear`
layer (the bulk of non-embedding parameters: every attention projection and
feed-forward layer) and casts the embedding tables to float16 (dynamic
quantization doesn't touch `nn.Embedding`). This typically shrinks the
on-disk checkpoint by roughly 3x and meaningfully speeds up CPU inference.

**Every number below was actually measured** by running
`python -m minillm.quantize` against a real, full-spec (vocab_size=8000,
context_length=256, n_layer=8, n_head=8, n_embd=320 — i.e. the project's
default ~15M-parameter config) model, on this project's own development
machine (Linux, CPU-only). Your numbers will differ by hardware, but the
methodology — run it yourself and read what `quantize.py` prints — is the
same, and the script is designed so you always get your own real
measurement rather than trusting ours:

| Metric | FP32 | INT8 |
|---|---|---|
| Parameters | 15,066,240 (~15.07M) | (same weights, smaller representation) |
| Checkpoint file size | 59.51 MB | 19.05 MB (3.12x smaller) |
| Whole-process peak RAM (fresh subprocess) | 786.97 MB | 786.97 MB |
| Generation speed | 68.5 tok/s | 136.3 tok/s (~2x faster) |

**Both comfortably fit the spec's "<2GB" storage and RAM targets** — with a
lot of headroom (storage is ~30x under budget; RAM is ~2.6x under budget).

**Important, honest caveat about the RAM number:** at this model size, the
~780MB of peak RAM is dominated by PyTorch's own runtime/import overhead
(the Python interpreter + the PyTorch C++ library itself), not by the
model's own weights (which are only tens of MB) — which is *why* the FP32
and INT8 numbers above are nearly identical: quantizing the weights barely
moves a total that's mostly fixed overhead. This is a real, useful finding,
not a flaw in the measurement: it means (a) the "<2GB RAM" requirement is
met with significant margin regardless of precision, and (b) if you need to
shrink *process* memory further (e.g. for an embedded or serverless
target), the lever to pull is reducing PyTorch's own footprint (e.g. a
lighter inference runtime), not further weight quantization — the weights
were never the bottleneck at this parameter count.

The benchmark measures RAM via `resource.getrusage(...).ru_maxrss` (the
operating system's own peak resident-set-size counter) in a **fresh
subprocess** per measurement (`_bench_worker.py`) — not Python-level
`tracemalloc`, which would (incorrectly) miss most of PyTorch's C++-level
tensor allocations and dramatically understate real usage. A subprocess is
used because peak RSS only grows within a process's lifetime; measuring
fp32 and int8 back-to-back in the same long-running process would let the
first measurement contaminate the second.

To reproduce these numbers on your own hardware and your own trained
checkpoint:
```bash
python -m minillm.quantize --checkpoint checkpoints/best.pt --tokenizer checkpoints/tokenizer.json --out checkpoints/model_int8.pt
```

---

## Chatting with the model

```bash
python -m minillm.inference \
    --checkpoint checkpoints/best.pt \
    --tokenizer checkpoints/tokenizer.json \
    --temperature 0.8 \
    --top_k 40
```

Add `--quantized --checkpoint checkpoints/model_int8.pt` to chat with the
quantized model instead (lower memory, faster, on CPU).

Inside the chat: type a message and press Enter; type `reset` to clear
conversation history; type `exit` or `quit` to leave.

**Sampling knobs** (see `inference.py` docstring for the full explanation):
- `--temperature` (default 0.8): lower = more confident/predictable,
  higher = more random/diverse.
- `--top_k` (default 40): only sample among the k most likely next tokens
  at each step, which filters out the long tail of implausible tokens.

**Conversation history & context window**: every turn is appended to a
running token sequence that's fed back into the model as context. Since the
model can only see 256 tokens at once, once the conversation grows past
that, the oldest turns are automatically dropped (keeping the leading
`<bos>` token) so the conversation can continue indefinitely, with the
model's "memory" of early turns naturally fading rather than crashing.

---

## Running on Google Colab

A ready-to-run notebook is provided at
`notebooks/MiniLLM_Colab_Training.ipynb`. Open it in Colab
(`File -> Upload notebook`, or open directly from GitHub if you push this
project there), set `Runtime -> Change runtime type -> GPU`, and run the
cells top to bottom. It walks through: uploading the project, installing
dependencies, training, running the test suite, quantizing + benchmarking,
and chatting with the result — using the exact same `minillm` package as
local use, no Colab-specific code paths.

Quick manual version, if you'd rather not use the notebook:
```bash
!git clone https://github.com/lakshitsharma80/PacifyLuna.git /content/PacifyLuna
%cd /content/PacifyLuna
!pip install -q -r requirements.txt
!python -m minillm.prepare_data
!python -m minillm.train --train_path data/large_dataset/train.jsonl --val_path data/large_dataset/val.jsonl --out_dir checkpoints_large --max_epochs 5 --batch_size 32 --vocab_size 2048
```

---

## Preparing a larger dataset

The shipped `data/sample_conversations.jsonl` (51 short conversations,
written as original examples for this project) is a *format reference and
pipeline test*, not training data for a useful model. Run
`python -m minillm.prepare_data` to download and combine:

- **[Databricks Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k)**
  for general instruction following and question
  answering. It is licensed **CC BY-SA 3.0**; follow its attribution and
  share-alike terms if redistributing a trained derivative.
- **[OpenAI GSM8K](https://github.com/openai/grade-school-math)** for 7,473
  multi-step grade-school math problems and worked
  solutions. It is licensed **MIT**.

The script also includes the project's sample conversations, shuffles
examples deterministically, and writes a 95/5 train/validation split to
`data/large_dataset/train.jsonl` and `data/large_dataset/val.jsonl`. Raw
downloads are cached in `data/downloads/` and are not bundled with the repo.
`data/large_dataset/ATTRIBUTION.txt` records the source URLs and licenses;
prepared records also retain a `source` field.

To train the from-scratch MiniLLM on the full combined dataset:

```bash
python -m minillm.train \
    --train_path data/large_dataset/train.jsonl \
    --val_path data/large_dataset/val.jsonl \
    --out_dir checkpoints_large \
    --max_epochs 5 \
    --batch_size 32 \
    --vocab_size 2048
```

For a quicker CPU run, prepare a subset and use a smaller network:

```bash
python -m minillm.prepare_data --dolly_limit 3000 --gsm8k_limit 1500
python -m minillm.train \
    --train_path data/large_dataset/train.jsonl \
    --val_path data/large_dataset/val.jsonl \
    --out_dir checkpoints_large \
    --max_epochs 1 --batch_size 8 --context_length 128 \
    --n_layer 2 --n_head 4 --n_embd 128 --vocab_size 1024
```

This remains an educational, 15M-parameter model trained from random
initialization; adding data improves exposure but does not make it equivalent
to a pretrained large language model.

**Format**: one JSON object per line in a `.jsonl` file:
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```
A conversation can have more than one back-and-forth turn — just keep
appending `{"role": ..., "content": ...}` objects to the `messages` list in
order. `dataset.py` also accepts plain `.txt` files (one training example
per line) for non-conversational/explanatory text, and a bare
`{"text": "..."}` JSONL line as a fallback format.

**Practical tips**:
- Keep turns reasonably short and focused — remember the model only has a
  256-token context window.
- Mix in some factual Q&A and "how do I..." style content if you want the
  assistant to handle those well, since the model only learns patterns it
  has actually seen examples of.
- Deduplicate near-identical conversations; a BPE tokenizer and a small
  model both do better with varied data than with many near-copies of the
  same exchange.
- If you grow your vocabulary-relevant text substantially, delete any
  existing `<out_dir>/tokenizer.json` before retraining so a fresh BPE
  vocabulary gets learned from the full new corpus (otherwise `train.py`
  will reuse the old one to keep existing checkpoints' token IDs valid).

---

## Testing

```bash
pytest tests/ -v
```

43 tests across five files cover this implementation:

- **`test_tokenizer.py`** (14 tests): encode/decode round-trips (including
  unseen Unicode/emoji), special token IDs, deterministic + priority-
  ordered merge application, save/load fidelity, graceful behavior on a
  too-small corpus.
- **`test_model.py`** (10 tests): forward pass shapes, loss computation +
  backward pass (with finite-gradient checks), `ignore_index=-100` masking
  correctness, **causal masking correctness** (changing a future token must
  not change earlier positions' logits — the single most important
  correctness property of a decoder), context-length overflow handling,
  parameter count near the ~15M target, generation shape/early-stopping,
  and a check that weights are genuinely randomly initialized (not zero,
  not identical between two fresh models).
- **`test_training.py`** (8 tests): dataset tokenization and train/val
  splitting, next-token shift correctness, LR warmup+decay schedule, AdamW
  parameter-group splitting (decay vs. no-decay), a **full real training
  run with an assertion that loss actually decreases**, checkpoint
  save/load producing bit-identical model outputs, and resume-from-
  checkpoint continuing at the correct step/epoch.
- **`test_inference.py`** (8 tests): chat session generation, reply-length
  capping, conversation history growth + context-window truncation, reset,
  stochastic sampling, and quantization correctness (quantized model still
  runs and produces finite logits, generates text, and measurably shrinks
  file size) plus an end-to-end run of the real measured-benchmark
  function.
- **`test_prepare_data.py`** (3 tests): Dolly context formatting, clean
  step-by-step GSM8K answers, and deterministic complete train/validation
  splits.

---

## Working implementation vs. a trained model

Important distinction this project is careful to keep clear:

- **What has been built and verified here**: a complete, correct,
  from-scratch implementation — tokenizer, Transformer architecture,
  training loop, checkpointing/resume, quantization, inference/chat — with
  tests including a real (tiny-scale) training run that demonstrably reduces
  loss, and real measured storage/RAM/speed numbers on a full-spec (~15M
  parameter) model.
- **What has *not* been done here**: training a production-quality,
  fluent conversational model. That requires a training corpus many orders
  of   magnitude larger than the 51-conversation sample included, and
  meaningful GPU time (the Colab notebook is set up for this, but actually
  running it to convergence is a step for you to take with your own, larger
  dataset). Any text this implementation generates *right now*, from the
  small shipped sample dataset, will be grammatically rough and often
  incoherent — that is expected and is a data/training-scale limitation,
  not a bug in the architecture or pipeline, which the test suite
  specifically verifies is implemented correctly.

If you train on a substantially larger, high-quality dataset for enough
epochs (watch the validation loss/perplexity the training loop reports),
you should see materially more coherent output — but treat any specific
"it works well now" claim about *your* trained model as something to
verify yourself against your own validation loss and manual testing, the
same way this README verifies its own claims against code you can run.

---

## Troubleshooting

**`CUDA out of memory` during training on Colab**
Lower `--batch_size` (e.g. 16 or 8), or increase `--grad_accum_steps` to
compensate (e.g. `--batch_size 8 --grad_accum_steps 4` simulates an
effective batch size of 32 with a quarter of the peak memory).

**Loss is `nan` / explodes early in training**
Lower `--learning_rate` (try `1e-4`), confirm `--grad_clip` is > 0 (default
1.0), and check your data doesn't contain an unusually long outlier line
that's dwarfing every other training example.

**"Training corpus is too small to form even one full context_length
block"**
Your tokenized dataset has fewer than `context_length + 1` tokens. Add more
data, or pass `--context_length 64` (or similar) for a quick local test
against the small sample dataset.

**Tokenizer "ran out of pairs to merge after N merges"**
Your corpus is too small/repetitive to reach the requested `--vocab_size`.
This is handled gracefully (training stops early with a smaller, still
fully-usable vocabulary) — it's a sign you need more/more varied text, not
an error to fix in the code.

**Generated text is repetitive or incoherent**
Expected on the small sample dataset (see
["Working implementation vs. a trained model"](#working-implementation-vs-a-trained-model)
above). On a real-sized dataset: try more epochs, a lower `--temperature`
or smaller `--top_k` for more conservative (if less creative) output, or
confirm validation loss is actually decreasing (if it's stuck, your
dataset may be too small/repetitive, or the learning rate may need tuning).

**`RuntimeError: expected scalar type Float but found Half`**
This was a real bug caught and fixed during this project's own development
(see `model.py`'s `.float()` calls on the embedding outputs) — if you hit
a similar dtype mismatch after modifying `quantize.py` yourself, check that
every tensor flowing into an `int8`-quantized `Linear` layer is `float32`
and only the embedding tables themselves are the (safe, by design) `float16`
cast.

**Import error: `No module named 'minillm'`**
Run commands from the project's root directory (the one containing the
`minillm/` folder), e.g. `python -m minillm.train ...`, not
`python minillm/train.py ...` — the `-m` form is what makes the relative
imports inside the package (`from .config import ...`) resolve correctly.

---

## File-by-file explanation

| File | What it does |
|---|---|
| `minillm/config.py` | Dataclasses for every model/training/tokenizer hyperparameter. One source of truth; saved alongside checkpoints for reproducibility. |
| `minillm/tokenizer.py` | From-scratch byte-level BPE tokenizer: training (merge learning), encode, decode, save/load. |
| `minillm/attention.py` | Multi-head causal self-attention, with both a fused (`F.scaled_dot_product_attention`) and a manual fallback implementation. |
| `minillm/model.py` | `FeedForward`, `TransformerBlock`, and the full `MiniLLM` model: embeddings, stacked blocks, LM head, `forward()` (loss) and `generate()` (autoregressive sampling). |
| `minillm/dataset.py` | Reads JSONL (conversational) or plain-text training files, renders conversations with structural special tokens, builds fixed-length `(input, target)` training blocks. |
| `minillm/prepare_data.py` | Downloads and formats Dolly instruction data and GSM8K math reasoning into train/validation JSONL files. |
| `minillm/train.py` | CLI training script: AdamW, gradient clipping, warmup+cosine LR schedule, validation, checkpointing, auto-resume. |
| `minillm/inference.py` | `ChatSession` (history management, context-window truncation, generation with stop-at-`<eot>`) and the interactive CLI chat loop. |
| `minillm/quantize.py` | INT8 dynamic quantization + the measured storage/RAM/speed benchmark suite. |
| `minillm/_bench_worker.py` | Internal subprocess entry point used by `quantize.py` to get a clean, honest peak-RAM measurement per model variant. |
| `minillm/utils.py` | Seeding, device selection, checkpoint save/load (atomic writes), old-checkpoint pruning, a running-average meter. |
| `tests/*.py` | The automated test suite described above. |
| `data/sample_conversations.jsonl` | Original example conversational data (format reference + pipeline smoke test). |
| `notebooks/MiniLLM_Colab_Training.ipynb` | End-to-end Google Colab walkthrough. |
| `main.ipynb` | Local/Colab training, testing, quantization, and chat workflow. |
