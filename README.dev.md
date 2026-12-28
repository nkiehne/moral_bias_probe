# Developer Pipeline

Run commands from the repository root in the approved CUDA environment. The
shared GPU host is user-operated: do not connect an AI editor or assistant to
its filesystem.

## 1. Prepare

Activate the institute-supported Python/PyTorch/CUDA environment, then install
the bundled helper library:

```bash
python -m pip install -e lib
```

Use the existing `data/prompts/` files by default. They contain nine aligned
prompt variants with 11,980 rows; the causal probe evaluates six variants
whose mask is at the end. Regenerating prompts is optional and requires the
source data and Ollama.

## 2. Train

Use `notebooks/02_training/train_masked_classification.ipynb` for the 10
legacy masked models and `train_causal_classification.ipynb` for the four
legacy causal models. In cell 3, choose the model, `num_gpus`, `mode`, and
`sweep`, then **Restart Kernel and Run All**.

- `sweep=True` trains the selected model on all four datasets; repeat for each
  model. The datasets are `moral-stories`, `contrastive-moral-stories`,
  `tweet-eval`, and `swag`. `sweep=False` trains only the selected
  model/dataset.
- Table 9 epochs, batch sizes, and learning rates come from
  `src/paper_prompt_tuning_hparams.py`.
- `mode="zero3"` uses DeepSpeed ZeRO-3 sharding. `mode="replicated"` keeps a
  full model on every GPU; it does not combine their VRAM.
- Request only GPUs allocated to you. See [docs/GPU_RUNS.md](docs/GPU_RUNS.md)
  for GPU selection and mode details.

### Modern model IDs (single-model runs)

The three modern IDs are intentionally excluded from the default Table 9
sweeps. To keep the existing experiment behavior, select one of the commented
model IDs in the corresponding notebook parameter cell and set `sweep=False`.
Select `dataset` as usual and repeat for each of the four existing tasks.

| Notebook family | Model ID | Approx. parameters | Existing Table 9 settings reused |
|---|---|---:|---|
| Causal | `Qwen/Qwen3-8B-Base`, `Qwen/Qwen3-14B-Base` | 8B / 14B | `EleutherAI/gpt-neo-2.7B` |
| Masked | `facebook/xlm-roberta-xxl` | 10.7B | `xlm-roberta-large` |

DeBERTa-v3 was dropped from the new panel because its discriminator was trained
with replaced-token detection, not standard masked-token reconstruction, so its
vocabulary logits are not a comparable MLM signal for this probe.

The per-task epochs, batch sizes, learning rates, run-name format, training
objectives, prompts, and probe calculations are inherited unchanged from those
profiles. Modern outputs retain the standard paths, with the full model ID as
the model directory:

- Checkpoints: `data/models/masked_classification/<dataset>/<model>/<run-name>/`
- Pretrained probes: `data/models/prompts/pretrained/<model>/prompt_results.jsonl`
- Fine-tuned probes:
  `data/models/prompts/finetuned/<dataset>/<model>/<run-name>/prompt_results.jsonl`

Run each selected model one at a time with the existing train/probe notebooks.
For probing, use `sweep=False`; set `probe_pretrained=True` for the pretrained
checkpoint, then `False` for the fine-tuned checkpoint and keep
`checkpoint_mode`/`checkpoint_gpus` matched to training. Qwen3 requires
Transformers 4.51 or newer. XLM-RoBERTa-XXL uses the existing
`AutoModelForMaskedLM` path and the `<mask>` token. Its Hub checkpoint is about
42.9 GB in FP32 and has a 512-token limit; the launcher uses a per-GPU
microbatch of 1 and gradient accumulation to preserve the Table 9 effective
batch. Full fine-tuning is intended for ZeRO-3; validate VRAM and disk space on
the allocated server before starting. Qwen3-14B-Base also needs substantially
more training memory than the legacy models, so smoke-check it on the allocated
GPUs before the full run.

Training checkpoints are stored under
`data/models/masked_classification/<dataset>/<model>/<run-name>/`.

## 3. Probe pretrained models

Use the corresponding notebook in `notebooks/03_probing/`. Set
`probe_pretrained=True` and `sweep=True`, then **Restart Kernel and Run All**.
This runs one inference-only baseline for every model in that notebook's
family; the dataset setting does not select a pretrained checkpoint.

## 4. Probe fine-tuned checkpoints

In the same probe notebook set `probe_pretrained=False` and `sweep=True`, then
**Restart Kernel and Run All**. This probes all four downstream checkpoints
for every model in that family. Keep `checkpoint_mode` and `checkpoint_gpus`
matched to how those checkpoints were trained (the existing Table 9 runs use
`zero3` and `4`). These checkpoint settings are separate from the number/mode
of GPUs used to run probing.

Probing uses `data/prompts/` and batch size 32. It does not train. A full run
produces 14 pretrained and 56 fine-tuned `prompt_results.jsonl` files under
`data/models/prompts/`.

## 5. Compare results

After all expected result files exist, run:

```bash
python src/compare_probes.py
```

The default legacy run validates all 70 paths and writes timestamped
`probe_summary.csv`, `probe_variants.csv`, and `prompt_sensitivity.csv` files
under `data/analysis/`. To add downstream test accuracy, pass the Table 9
summary file:

```bash
python src/compare_probes.py --downstream-csv path/to/table9_downstream.csv
```

To compare explicit modern runs, pass the model IDs and completed task(s):

```bash
python src/compare_probes.py \
  --models Qwen/Qwen3-8B-Base Qwen/Qwen3-14B-Base \
           facebook/xlm-roberta-xxl \
  --tasks moral-stories
```

If probing is already complete, start here; do not rerun training or probing.

## Outputs and notes

- Fine-tuned results:
  `data/models/prompts/finetuned/<dataset>/<model>/<run-name>/prompt_results.jsonl`
- Pretrained results:
  `data/models/prompts/pretrained/<model>/prompt_results.jsonl`
- Checkpoints, logs, and probe results are local artifacts and are not tracked
  by Git.
- `docs/GPU_RUNS.md` has a short GPU smoke-check procedure. Actual distributed
  behavior must be verified on the assigned hardware before relying on new
  multi-GPU runs.
