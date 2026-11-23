# Moral Bias Probe

Research code and data for **[Analyzing Effects of Learning Downstream Tasks on Moral Bias in Large Language Models](https://aclanthology.org/2024.lrec-main.82/)**.

This repository studies how downstream training changes a model’s judgments about social norms, and whether those judgments stay stable across different prompt wordings.

If you only need the practical path to results, start with the quick run order below.

## Quick developer run order

### 1) Install the local helper library

The notebooks depend on the bundled `fastmodellib` package.

```powershell
python -m pip install -e lib
```

Why: this makes `import fastmodellib` work in the notebooks and scripts.

### 2) Inspect the cleaned probe data

Open `data/prompts/prompt_*.jsonl` or run the small sanity check in this README.

Why: these files are the main inputs for probing and already contain the aligned prompt variants.

### 3) Recreate prompts only if you have the missing external assets

Run `notebooks/01_data_prep/prompt_generation_llama.ipynb` or `src/llama_prompt_gen.py` only if you also have:

- the Social Chemistry TSV
- the legacy LLaMA checkpoint folder
- `params.json`
- `tokenizer.model`

Why: this step regenerates the raw prompt files in `data/prompts_llama/` before alignment filtering.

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

## Repository structure

| Location | Purpose |
| --- | --- |
| [`lib/fastmodellib/`](lib/fastmodellib/) | Local helper library used by the training and probing notebooks. |
| [`src/social_chem.py`](src/social_chem.py) | Loads and joins Social Chemistry with Moral Stories. |
| [`src/llama_prompt_gen.py`](src/llama_prompt_gen.py) | Legacy LLaMA-based prompt generation script. |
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

The repo is **not** a fully self-contained reproduction environment. Missing external pieces include:

- `fastmodellib` source package if it is not installed from `lib/`
- the Social Chemistry TSV used to rebuild prompts
- legacy LLaMA weights and tokenizer files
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

- [Research guide](docs/RESEARCH_GUIDE.md) — file map, methodology, reproduction notes, and known limitations.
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
