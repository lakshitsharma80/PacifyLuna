# PacifyLuna (Fixed v0.2.0 — Google Colab T4 Ready)

Complete bug-fixed recreation of `lakshitsharma80/PacifyLuna`, updated for **every recommendation from GitHub Discussion #216652** (*"How can I train my model?? How many epochs I need?"*).

## Bugs Fixed from the Original Repository
1. **Quantized Checkpoint Crash (`quantize.py` ↔ `inference.py`)**: `save_quantized()` previously wrote a raw `state_dict` without `model_config`, causing `inference.py --quantized` to crash with `KeyError: 'model_config'`. Fixed by saving a structured dict with `model_config`, `model_state_dict`, and `is_quantized: True` (plus regression test).
2. **Train/Val Data Leakage & Prompt Parroting (`dataset.py`)**: Previously sliced a flat token stream (cutting conversations in half) and computed loss on `<user>` tokens. Now splits at the conversation level, deduplicates exact matches, and supports **Stage 1 (`pretrain`)** and **Stage 2 (`sft`) with assistant-only loss masking**.
3. **Slow FP32-Only Training on Colab T4 (`train.py`, `model.py`)**: Added automatic **FP16/BF16 AMP** + `GradScaler`, exact gradient-accumulation scaling on partial final batches, and removed the unconditional `.float()` cast on embeddings during CUDA training.
4. **Missing Decoding Controls (`model.py`, `inference.py`)**: Added **`top_p` (nucleus sampling)** and **`repetition_penalty`** alongside `temperature` and `top_k`.
5. **Missing Early Stopping / Loss Plots / Sanity Check (`train.py`)**: Added `--overfit_test 20`, `--patience` early stopping, automatic overfitting warning when `val_loss` climbs while `train_loss` drops, `tokens_seen` tracking, `loss_history.json`, and `loss_curve.png`.
6. **Dead Code & Missing CLI Flags (`tokenizer.py`, `train.py`)**: Removed dead `if pair_counts...` branch in `tokenizer.py`; exposed `--lr_schedule`, `--keep_last_n_checkpoints`, `--patience`, `--mode`, `--amp`, `--overfit_test`, `--init_from`, and `--plot_path`.
7. **Repo Hygiene**: Removed committed `__pycache__/` folders and added a proper `.gitignore`.

## Recommended Training Workflow (Colab T4 GPU)

Open `notebooks/MiniLLM_Colab_Training.ipynb` in Google Colab (Runtime → Change runtime type → **T4 GPU**), or run via CLI:

```bash
# 1. Pipeline sanity check (memorize 20 conversations first — kr1shhna's advice)
python -m minillm.train --train_path data/sample_conversations.jsonl --overfit_test 20 --max_epochs 15 --eval_interval 5 --out_dir checkpoints_overfit

# 2. Download, clean & deduplicate Dolly 15K + GSM8K
python -m minillm.prepare_data --out_dir data/large_dataset

# 3. Stage 1 — Pre-training (next-token prediction)
python -m minillm.train --mode pretrain --train_path data/large_dataset/train.jsonl --val_path data/large_dataset/val.jsonl --max_epochs 3 --batch_size 32 --grad_accum_steps 2 --learning_rate 5e-4 --out_dir checkpoints_pretrain

# 4. Stage 2 — Chat / Instruction SFT (assistant-only loss masking)
python -m minillm.train --mode sft --init_from checkpoints_pretrain/best.pt --tokenizer_path checkpoints_pretrain/tokenizer.json --train_path data/large_dataset/train.jsonl --val_path data/large_dataset/val.jsonl --max_epochs 3 --batch_size 32 --grad_accum_steps 2 --learning_rate 2e-4 --patience 5 --out_dir checkpoints_sft

# 5. Quantize & benchmark FP32 vs INT8
python -m minillm.quantize --checkpoint checkpoints_sft/best.pt --out checkpoints_sft/model_int8.pt

# 6. Chat (with temperature, top_p & repetition penalty)
python -m minillm.inference --checkpoint checkpoints_sft/best.pt --temperature 0.7 --top_p 0.9 --repetition_penalty 1.15
```
