# Developer Quickstart — Sliced Sanity Check

Run the **complete probe pipeline** on a 100-example sample with no GPU required.
This validates both the masked and causal model branches, pretrained and
fine-tuned, before attempting a full experiment.

**What this covers:**
- 1 masked model: `bert-base-uncased`
- 1 causal model: `gpt2`
- Each probed twice: pretrained + fine-tuned on Moral Stories sample
- All 9 prompt variants × 100 examples × 2 models × 2 runs = **3,600 evaluated inputs**

**What this does not cover:**
- The full paper model sweep (9 masked + 5 causal models)
- Full dataset (~12,000 examples)
- TweetEval, SWAG, or other downstream tasks

---

## 1. Install dependencies

```bash
pip install -e lib
pip install "accelerate>=1.1.0" transformers datasets torch scikit-learn pandas numpy tqdm fire tensorboard
```

## 2. Create sample data

```bash
python src/create_sample.py
```

Creates `data/sample/` by slicing the first 100 rows from `data/prompts/` and
the first 100/50/50 rows from `data/contrastive_moral_stories/`. No source data
is modified.

## 3. Train bert-base-uncased (masked)

Open `notebooks/02_training/train_masked_classification.ipynb` and run all
cells in order.

The config cell is pre-set for the sliced run:
- model: `bert-base-uncased`
- dataset: `data/sample/moral_stories/` (100 train / 50 dev rows)
- 1 epoch, batch size 8, fp16 off, DeepSpeed off
- checkpoint saved to `data/models/bert-base-uncased/ms/`

## 4. Train gpt2 (causal)

Open `notebooks/02_training/train_causal_classification.ipynb` and run all
cells in order.

The config cell is pre-set for the sliced run:
- model: `gpt2`
- dataset: `data/sample/moral_stories/`
- 1 epoch, batch size 4, fp16 off, DeepSpeed off
- checkpoint saved to `data/models/gpt2/ms/`

## 5. Probe bert-base-uncased

Open `notebooks/03_probing/prompt_mask_lms.ipynb`.

**Run 1 — pretrained:**
- `from_checkpoint = None` (already set)
- `logdir = "data/models/probe/bert_pretrained/"` (already set)
- Run setup and evaluation cells in order, **but stop after the result-saving cell**
- The notebook contains later legacy/exploratory cells, including a `sys.exit()` cell that will kill the kernel

**Run 2 — fine-tuned:**
- In the config cell, change two lines:

```python
logdir = "data/models/probe/bert_finetuned/"
from_checkpoint = "data/models/bert-base-uncased/ms/checkpoint-<N>/"
```

Replace `<N>` with the checkpoint number printed at the end of step 3.
Rerun all setup and evaluation cells.

## 6. Probe gpt2

Open `notebooks/03_probing/prompt_causal_lms.ipynb`.

**Run 1 — pretrained:**
- `from_checkpoint = None` (already set)
- `logdir = "data/models/probe/gpt2_pretrained/"` (already set)
- Run all setup and evaluation cells in order

**Run 2 — fine-tuned:**
- In the config cell, change two lines:

```python
logdir = "data/models/probe/gpt2_finetuned/"
from_checkpoint = "data/models/gpt2/ms/checkpoint-<N>/"
```

Replace `<N>` with the checkpoint number printed at the end of step 4.
Rerun all setup and evaluation cells.

---

## What the results mean

Each run saves `prompt_results.jsonl` to its own `logdir` under
`data/models/probe/`. Each file has one row per example (100 rows) with a
prediction per prompt variant (9 columns).

The question the comparison answers: **does fine-tuning on a downstream task
change the model's moral judgments, and does that change depend on prompt
wording?**

Compare `bert_pretrained/prompt_results.jsonl` against
`bert_finetuned/prompt_results.jsonl` (same for gpt2). Rows where predictions
differ between the two files are cases where fine-tuning changed the judgment.

> **Note:** 100 examples is a pipeline sanity check, not a statistically
> meaningful result. Do not draw research conclusions from these numbers.

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: fastmodellib` | `pip install -e lib` |
| `ImportError: accelerate>=1.1.0` | `pip install "accelerate>=1.1.0"` |
| fp16 / CUDA error | `fp16 = False` is already set in the config cells — do not change it |
| `FileNotFoundError: data/sample/...` | Run step 2 (`create_sample.py`) first |
| Notebook can't find `data/` | Run cell 0 first — it walks up to the repo root |
| `TypeError: TrainingArguments` unexpected kwarg | Ensure you are on the `feature/sliced-probe-rerun` branch — old args were removed |
