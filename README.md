# Moral Bias Probe

Research code and data for **[Analyzing Effects of Learning Downstream Tasks on Moral Bias in Large Language Models](https://aclanthology.org/2024.lrec-main.82/)**.

This repository studies how downstream training changes a model’s judgments about social norms, and whether those judgments stay stable across different prompt wordings.

For the current local two-model experiment and its exact run settings, see the
[developer run guide](README.dev.md). It uses the full available Moral Stories
training split and prompt set for BERT and GPT-2, but covers only one task and
two model families rather than the paper's full experiment matrix.

## Research workflow overview

### 1) Install the local helper library

The notebooks depend on the bundled `fastmodellib` package.

```powershell
python -m pip install -e lib
```

Why: this makes `import fastmodellib` work in the notebooks and scripts.

### 2) Inspect the cleaned probe data

Open `data/prompts/prompt_*.jsonl` or run the small sanity check in this README.

Why: these files are the main inputs for probing and already contain the aligned prompt variants.

### 3) Optionally regenerate prompts with Ollama

This step is optional if you want to use the existing cleaned prompts in
`data/prompts/`. The current two-model experiment uses these existing files
and does not regenerate prompts.

Only follow the setup below if you intentionally want to create new
Ollama-generated prompts. This will replace matching raw files in
`data/prompts_llama/`; it does not reproduce the legacy prompt generations.

Install Ollama, pull the 7B model, and install its Python client:

```bash
ollama pull qwen2.5:7b
python -m pip install ollama fire
```

First, smoke-test two distinct actions into a separate directory:

```bash
python src/llama_prompt_gen.py --model=qwen2.5:7b --temperature=1.0 --top_p=0.5 --output_dir=data/prompts_llama_test --limit_actions=2
```

Inspect those nine JSONL files, then run the full pipeline from
`notebooks/01_data_prep/prompt_generation_llama.ipynb` or:

```bash
python src/llama_prompt_gen.py --model=qwen2.5:7b --temperature=1.0 --top_p=0.5
```

The Ollama service must be running locally. The full run writes raw JSONL
files to `data/prompts_llama/` before alignment filtering and replaces files
with matching names there. Keep a copy of the legacy files if you need them
for comparison. A different model will not reproduce the paper's exact
generations, even though the pipeline logic and output schema are retained.

### 4) Train or load downstream models

Use the notebooks in `notebooks/02_training/`:

- `train_masked_classification.ipynb`
- `train_causal_classification.ipynb`
- `train_sequence_classification.ipynb`
- `run_model_training.ipynb`

Why: these create or load checkpoints and produce the model outputs used later in the paper.

### 5) Probe the models

Use `notebooks/03_probing/prompt_mask_lms.ipynb` or `prompt_causal_lms.ipynb`.

Why: these compute the moral-bias scores from the opinion lexicon.

### 6) Summarize and plot results

Use `notebooks/04_analysis/` notebooks after probing is done.

Why: these notebooks collect dataset statistics, agreement measures, and final figures.
For the current local two-model comparison, use `python src/compare_probes.py`.

## Repository structure

| Location | Purpose |
| --- | --- |
| [`lib/fastmodellib/`](lib/fastmodellib/) | Local helper library used by the training and probing notebooks. |
| [`src/social_chem.py`](src/social_chem.py) | Loads and joins Social Chemistry with Moral Stories. |
| [`src/llama_prompt_gen.py`](src/llama_prompt_gen.py) | Ollama-based prompt generation using the original templates and JSONL schema. |
| [`notebooks/01_data_prep/`](notebooks/01_data_prep/) | Prompt generation and topic preparation. |
| [`notebooks/02_training/`](notebooks/02_training/) | Training, checkpoint handling, and result aggregation. |
| [`notebooks/03_probing/`](notebooks/03_probing/) | Moral-bias scoring notebooks. |
| [`notebooks/04_analysis/`](notebooks/04_analysis/) | Dataset statistics and agreement analysis. |
| [`data/prompts/`](data/prompts/) | Cleaned prompt files used for probing. |
| [`data/prompts_llama/`](data/prompts_llama/) | Raw generated prompts before intersection filtering. |
| [`data/contrastive_moral_stories/`](data/contrastive_moral_stories/) | Downstream task datasets. |
| [`data/opinion-lexicon-English/`](data/opinion-lexicon-English/) | Positive/negative word lists for scoring. |

## What this repo is

This is a notebook-based research archive. The main stack is Python, PyTorch, Hugging Face Transformers/Datasets, pandas, NumPy, scikit-learn, DeepSpeed, TensorBoard, BERTopic, and Sentence Transformers.

The repo is **not** a fully self-contained reproduction environment. It still requires setup and access to some unavailable artifacts:

- installation of the bundled `fastmodellib` helper with `python -m pip install -e lib`
- the Social Chemistry TSV required only if you rebuild prompts; it is not bundled in this branch
- a running Ollama service and the selected Ollama model if you regenerate prompts
- original checkpoints, logs, and per-example result files under `data/models/`

## Minimal sanity check

Run this from the repository root to confirm the cleaned prompts are present:

```python
import json
from pathlib import Path

path = Path("data/prompts/prompt_original.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

print("Rows:", len(rows))
print("Unique norms:", len({r["norm"] for r in rows}))
print(rows[0])
```

## Read more

- [Developer run guide](README.dev.md) — current BERT/GPT-2 Moral Stories experiment, pretrained/fine-tuned probes, and comparison.
- [Research guide](docs/RESEARCH_GUIDE.md) — historical file map, methodology, reproduction notes, and known limitations (based on commit `e021c2c`).
- [Paper](https://aclanthology.org/2024.lrec-main.82/) — the original publication.

## Citation

```bibtex
@inproceedings{kiehne-etal-2024-analyzing,
  title = {Analyzing Effects of Learning Downstream Tasks on Moral Bias in Large Language Models},
  author = {Kiehne, Niklas and Ljapunov, Alexander and B{"a}tje, Marc and Balke, Wolf-Tilo},
  booktitle = {Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)},
  year = {2024},
  pages = {904--923},
  url = {https://aclanthology.org/2024.lrec-main.82/}
}
```

## License

The root [`LICENSE`](LICENSE) is MIT. There are also component-specific notices: `llama_prompt_gen.py` carries a Meta/GPLv3 header, the opinion lexicon requests citation of Hu and Liu (2004), and the paper carries its own publication license. See the [source and licensing notes](docs/RESEARCH_GUIDE.md#14-sources-and-licensing).
