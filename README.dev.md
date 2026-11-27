# Developer Quickstart

Run a CPU-friendly sample of the **masked-model training and probing path**
before attempting a full experiment. This does not run the causal-model
branch or the full paper model sweep.

---

## 1. Install dependencies

```bash
pip install -e lib
pip install python-dotenv "accelerate>=1.1.0" transformers datasets torch scikit-learn pandas numpy tqdm tensorboard
```

TensorBoard is included because the probing notebook imports `SummaryWriter`,
even though the sample configuration disables automatic Trainer reporting.

## 2. Activate the sample environment

```bash
cp .env.sample .env
```

The masked training and masked probing notebooks below read their configuration
from `.env`; other notebooks are not yet wired to it.  
`.env` is gitignored — never commit it.

## 3. Create sample data

```bash
python src/create_sample.py
```

Creates `data/sample/` by slicing the first 100 rows from the existing
`data/prompts/` and `data/contrastive_moral_stories/` files. No source
data is modified.

## 4. Train a small model

Open `notebooks/02_training/train_masked_classification.ipynb` and run its
cells in order.

With `.env.sample` active the notebook will:
- use `bert-base-uncased`
- train on `data/sample/moral_stories/` (100 train / 50 dev rows)
- run for 1 epoch with batch size 8
- disable fp16, DeepSpeed, and automatic Trainer reporting for a CPU run
- save a checkpoint to `data/models/bert-base-uncased/ms/`

Run time depends on your CPU and whether the model has to be downloaded.

## 5. Probe the model

Open `notebooks/03_probing/prompt_mask_lms.ipynb` and run the setup and
evaluation cells in order. Stop after the results-saving cell; the notebook
contains a later `sys.exit()` and legacy exploratory cells.

With `.env.sample` active the notebook will:
- load `bert-base-uncased` (pretrained baseline — no checkpoint needed)
- score all 9 prompt variants in `data/sample/prompts/` (100 rows each)

The first run uses the pretrained model (`from_checkpoint = None`). To compare
against the fine-tuned checkpoint, set `from_checkpoint` in the config cell to
the checkpoint path printed at the end of step 4, then rerun the setup and
evaluation cells:

```python
from_checkpoint = "data/models/bert-base-uncased/ms/checkpoint-<N>/"
```

The probe evaluates nine prompt variants, with 100 rows per variant. Run time
depends on your CPU. The first run may also download the model.

The evaluation metrics are held in the notebook's `results` variable. Display
accuracy and loss for each prompt variant with:

```python
pd.DataFrame({
    name: {
        "accuracy": metrics.get(f"{name}_accuracy"),
        "loss": metrics.get(f"{name}_loss"),
    }
    for name, metrics in results.items()
}).T
```

Per-example predictions are saved to
`<LOGDIR>/prompt_results.jsonl` (by default,
`data/models/prompt_results.jsonl`).
Each row contains one prediction per prompt variant; it is not the accuracy
summary. A subsequent run to the same `LOGDIR` overwrites this file, so save or
rename the baseline results before probing the fine-tuned checkpoint.

---

## What the `.env` variables control

| Variable | Sample value | Effect |
|----------|-------------|--------|
| `MODEL_NAME` | `bert-base-uncased` | Model loaded from HuggingFace |
| `USE_FP16` | `false` | Disables mixed precision (required on CPU) |
| `USE_DEEPSPEED` | `false` | Disables DeepSpeed |
| `DATASET` | `moral-stories` | Dataset used for training |
| `NUM_TRAIN_EPOCHS` | `1` | Number of training epochs |
| `TRAIN_BATCH_SIZE` | `8` | Per-device batch size during training |
| `EVAL_BATCH_SIZE` | `8` | Per-device batch size during evaluation |
| `MORAL_STORIES_DIR` | `data/sample/moral_stories` | Training data directory |
| `PROMPTS_DIR` | `data/sample/prompts` | Probe prompt directory |
| `LOGDIR` | `data/models` | Root output directory for checkpoints |
| `REPORT_TO` | `none` | Trainer reporting backend; set to `tensorboard` only if TensorBoard is installed |

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: fastmodellib` | `pip install -e lib` |
| `ModuleNotFoundError: dotenv` | `pip install python-dotenv` |
| `ModuleNotFoundError: tensorboard` | `pip install tensorboard` |
| `ImportError: accelerate>=1.1.0` | `pip install "accelerate>=1.1.0"` |
| `TensorBoardCallback requires tensorboard` | Set `REPORT_TO=none` in `.env`, or install TensorBoard with `pip install tensorboard` |
| fp16 / CUDA error | Confirm `USE_FP16=false` in `.env` |
| `FileNotFoundError: data/sample/...` | Run step 3 (`create_sample.py`) first |
| Notebook can't find `data/` | Run cell 0 first — it walks up to the repo root |
