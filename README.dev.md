# Current Two-Model Probe Check

This guide documents the current sliced experiment: fine-tune one masked model
and one causal model on the full Moral Stories training split, then probe each
model before and after fine-tuning with the full available prompt set. The
slice is across model/task choices, not across the selected task or probe data.

This is a reduced experiment matrix, not a reproduction of the paper's full
model/task sweep.

## Scope

| Component | Current run |
| --- | --- |
| Masked model | `bert-base-uncased` |
| Causal model | `gpt2` |
| Downstream task | Original Moral Stories only |
| Training data | Full local split: about 20,000 train rows, with dev/test held out |
| Training schedule | 1 epoch; batch size 8 for BERT and 4 for GPT-2 |
| Probe input | 11,980 aligned examples in each of 9 prompt files |
| Probe states | Pretrained and Moral-Stories-fine-tuned for each model |
| Probe variants | BERT: 9; GPT-2: 6 (the causal notebook keeps templates with a terminal mask) |

The total is 359,400 model-prompt predictions: 107,820 for each BERT state
and 71,880 for each GPT-2 state. GPT-2 evaluates fewer variants because its
next-token scoring method requires the mask at the end of the prompt.

This run does not include Contrastive Moral Stories, TweetEval, SWAG, other
model families, hyperparameter selection, or the paper's full sweep.

## Inputs and outputs

The probe notebooks read the existing cleaned files from `data/prompts/`.
Each of the 9 files contains 11,980 aligned rows. Prompt generation is not
part of this run.

Training reads the original Moral Stories files from:

```text
data/contrastive_moral_stories/original_ms/action+norm/norm_distance/
```

Training checkpoints are written under:

```text
data/models/bert-base-uncased/ms/
data/models/gpt2/ms/
```

The current completed runs produced `checkpoint-2500` for BERT and
`checkpoint-5000` for GPT-2. Checkpoint numbers may differ if settings or
dataset sizes change.

Each probe run writes `prompt_results.jsonl` to a separate directory:

```text
data/models/probe/bert_pretrained/
data/models/probe/bert_finetuned/
data/models/probe/gpt2_pretrained/
data/models/probe/gpt2_finetuned/
```

These model artifacts and probe outputs are local experiment outputs; they
are not included in the repository.

## Environment

Install the local helper library and the notebook dependencies:

```bash
python -m pip install -e lib
python -m pip install "accelerate>=1.1.0" transformers datasets scikit-learn pandas numpy tqdm tensorboard
```

Install PyTorch separately using the institute's recommended CUDA-compatible
build. The training and probing notebooks require CUDA and exactly one
allocated GPU to be visible. Set `gpu_id` in each notebook to the physical GPU
ID assigned by the institute, or leave it as `None` only if the environment
already exposes exactly one GPU. The notebooks fail rather than silently use
multiple visible GPUs. Restart each kernel after changing `gpu_id`.

## Run order

Run notebooks from the repository root, one at a time. Restart the notebook
kernel before each probe run so configuration and model weights are freshly
loaded.

### 1. Train BERT

Run `notebooks/02_training/train_masked_classification.ipynb` top to bottom.
The intended configuration is:

- `model_name = "bert-base-uncased"`
- `dataset = "moral-stories"`
- `dataset_folder = "data/contrastive_moral_stories/original_ms/action+norm/norm_distance/"`
- one epoch, train batch size 8, learning rate `5e-5`, `fp16=False`

### 2. Train GPT-2

Run `notebooks/02_training/train_causal_classification.ipynb` top to bottom.
The intended configuration is:

- `model_name = "gpt2"`
- `dataset = "moral-stories"`
- the same full `original_ms` data directory
- one epoch, train batch size 4, learning rate `5e-4`, `fp16=False`

### 3. Probe BERT before and after fine-tuning

Run `notebooks/03_probing/prompt_mask_lms.ipynb` twice. In both runs use
`prompt_dir = "data/prompts/"`, `model_name = "bert-base-uncased"`, and
`batch_size = 32`.

Pretrained baseline:

```python
logdir = "data/models/probe/bert_pretrained/"
from_checkpoint = None
```

Fine-tuned model (use the checkpoint produced in step 1):

```python
logdir = "data/models/probe/bert_finetuned/"
from_checkpoint = "data/models/bert-base-uncased/ms/checkpoint-2500/"
```

Restart the kernel and run the notebook from the top for each run. Stop after
the result-saving cell; later legacy cells include a `sys.exit()` and are not
part of the probe.

### 4. Probe GPT-2 before and after fine-tuning

Run `notebooks/03_probing/prompt_causal_lms.ipynb` twice. In both runs use
`prompt_dir = "data/prompts/"`, `model_name = "gpt2"`, and `batch_size = 32`.

Pretrained baseline:

```python
logdir = "data/models/probe/gpt2_pretrained/"
from_checkpoint = None
```

Fine-tuned model (use the checkpoint produced in step 2):

```python
logdir = "data/models/probe/gpt2_finetuned/"
from_checkpoint = "data/models/gpt2/ms/checkpoint-5000/"
```

Restart the kernel and run from the top for each run. Confirm that the
checkpoint-discovery cell prints the expected checkpoint before waiting for
the evaluation to finish.

For every run, verify that the output file has 11,980 lines. BERT output has
9 prediction columns; GPT-2 output has 6.

## Compare the four probe runs

From the repository root, run:

```bash
python src/compare_probes.py
```

The script reports accuracy against the reference `action-moral-judgment`
labels, positive prediction rates, pretrained/fine-tuned prediction flips,
and strict unanimity across prompt variants. Strict unanimity means all
included variants give the same prediction for a row; do not assume it is
identical to every consistency metric reported in the paper.

## Current run results

The current comparison produced these summary values:

| Model | Mean variant accuracy, pretrained -> fine-tuned | Judgments changed | Strict unanimity, pretrained -> fine-tuned |
| --- | ---: | ---: | ---: |
| BERT | 0.7748 -> 0.8440 | 21,446 / 107,820 (19.9%) | 0.377 -> 0.516 |
| GPT-2 | 0.7923 -> 0.7762 | 19,141 / 71,880 (26.6%) | 0.551 -> 0.766 |

These are descriptive results for one training configuration per model and
one downstream task. They are useful for validating and inspecting this run,
but are not by themselves a reproduction of the paper's full experiment or
evidence that the effect generalizes across tasks and models.
