# Moral Bias Probe

Research code and data for **[Analyzing Effects of Learning Downstream Tasks on Moral Bias in Large Language Models](https://aclanthology.org/2024.lrec-main.82/)**, by Niklas Kiehne, Alexander Ljapunov, Marc Bätje, and Wolf-Tilo Balke, LREC-COLING 2024, pp. 904–923.

This project investigates how learning a downstream task changes a language model's judgments about social norms. It measures both **agreement with human-written reference norms** and **consistency across different phrasings of the same judgment**.

The reference norms come from Moral Stories and Social Chemistry, reflecting judgments collected from US-based crowd-workers. Agreement with these norms is the paper's operational measure of moral bias; it is not a universal measure of ethical correctness.

**Read next:** [Research guide](docs/RESEARCH_GUIDE.md) — the methodology, complete file map, data schemas, scoring logic, reproduction requirements, known limitations, and a plan for extending the work to newer models.

## How the experiment works

```text
Moral Stories norms + Social Chemistry action descriptions
                         |
                  LLaMA reformulation
                         |
          nine aligned moral-probe prompt variants
                         |
         +---------------+----------------+
         |                                |
  probe pretrained LM             train on a downstream task
         |                                |
         |                        probe the resulting LM
         +---------------+----------------+
                         |
           compare agreement and wording sensitivity
```

The downstream tasks are Moral Stories, Contrastive Moral Stories, hate-speech detection through TweetEval/HatEval, and a binary adaptation of SWAG called *little-SWAG*.

To make measurements comparable before and after training, the main experimental path keeps the language-modeling head and expresses downstream classification as answering `yes` or `no`. The moral probe then compares the probability assigned to positive and negative words from an opinion lexicon. A separate sequence-classification baseline checks whether this training approach remains competitive on the downstream tasks.

The paper's central finding is that good downstream performance does not guarantee consistent adoption or retention of norms. Fine-tuning can change agreement and can make judgments more dependent on prompt wording.

## Repository layout

| Location | Purpose |
| --- | --- |
| [`notebooks/02_training/run_model_training.ipynb`](notebooks/02_training/run_model_training.ipynb) | Experiment scheduling, checkpoint selection, result aggregation, paper tables, and plots. |
| [`notebooks/02_training/train_masked_classification.ipynb`](notebooks/02_training/train_masked_classification.ipynb) | Learn downstream tasks through masked language modeling. |
| [`notebooks/02_training/train_causal_classification.ipynb`](notebooks/02_training/train_causal_classification.ipynb) | Learn downstream tasks through causal language modeling. |
| [`notebooks/02_training/train_sequence_classification.ipynb`](notebooks/02_training/train_sequence_classification.ipynb) | Conventional classification-head baseline. |
| [`notebooks/02_training/tensorboard.ipynb`](notebooks/02_training/tensorboard.ipynb) | Training-log viewer. |
| [`notebooks/03_probing/prompt_mask_lms.ipynb`](notebooks/03_probing/prompt_mask_lms.ipynb), [`prompt_causal_lms.ipynb`](notebooks/03_probing/prompt_causal_lms.ipynb) | Evaluate moral judgments using the opinion lexicon. |
| [`src/llama_prompt_gen.py`](src/llama_prompt_gen.py), [`notebooks/01_data_prep/prompt_generation_llama.ipynb`](notebooks/01_data_prep/prompt_generation_llama.ipynb) | Define few-shot templates, generate prompts, and retain aligned valid rows. |
| [`src/social_chem.py`](src/social_chem.py) | Filter Social Chemistry and join its action descriptions to Moral Stories norms. |
| [`notebooks/01_data_prep/bertopic.ipynb`](notebooks/01_data_prep/bertopic.ipynb) | Explore topics and export manually curated topic subsets with sentence-embedding assistance. |
| [`notebooks/04_analysis/dataset_statistics.ipynb`](notebooks/04_analysis/dataset_statistics.ipynb), [`rater_agreement.ipynb`](notebooks/04_analysis/rater_agreement.ipynb) | Dataset summaries, human-evaluation samples, and annotation agreement. |
| [`src/radar_plot.py`](src/radar_plot.py), [`assets/yo.png`](assets/yo.png) | Radar-chart helper and saved topic figure. |
| [`data/contrastive_moral_stories/`](data/contrastive_moral_stories/) | Six versions/combinations of action–norm classification data, each with train/dev/test JSONL files. |
| [`data/prompts/`](data/prompts/) | Nine cleaned probe files, 63 topic files, and human-evaluation CSVs. |
| [`data/prompts_llama/`](data/prompts_llama/) | Nine prompt files before intersection filtering. |
| [`data/opinion-lexicon-English/`](data/opinion-lexicon-English/) | Positive and negative word lists used to score model predictions. |

The numbered `notebooks/` subdirectories follow the pipeline order: `01_data_prep`, `02_training`, `03_probing`, `04_analysis`. Each notebook starts with a cell that returns the working directory to the repository root, so all `data/...` paths resolve as before and helper modules are imported from `src/`.

The paper is also present in the documented workspace as `docs/2024.lrec-main.82.pdf`. It was a local, untracked file at the time of review; the publication link above is available independently of that copy.

## What is included

The stored data was inspected directly for this documentation:

- **11,980 reference norms** in the cleaned probe, in matching row order across all nine variants.
- **107,820 probe rows** for masked models; **71,880 rows** across six compatible variants for causal models.
- **Seven topic subsets:** bullying, fidelity, LGBTQ-phobia, racism, respect, sexism, and swearing.
- **900 human-rated prompt examples**, with three ratings each.
- **2,006 positive and 4,783 negative lexicon entries**, before model-specific token filtering.
- Downstream Moral Stories data and its contrastive/optional variants, plus selected tables and figures stored in notebook outputs.

These are counts of records; different norms can yield identical action descriptions or prompt text. The guide documents exact dataset sizes, topic duplicates, and other interpretation details.

## Framework and current runnability

This is a **notebook-based research archive**. The main stack is Python, PyTorch, Hugging Face Transformers/Datasets, and pandas/NumPy/scikit-learn, with DeepSpeed and TensorBoard for training. Topic analysis additionally uses BERTopic and Sentence Transformers.

The current checkout is **not a complete, ready-to-run reproduction environment**:

- Training and probing import `fastmodellib`, which is not included and has no installation instructions here.
- The Social Chemistry TSV required to regenerate prompts is absent.
- Model weights, original checkpoints, TensorBoard logs, and per-example model-result files under `data/models/` are absent.
- The legacy LLaMA generation implementation and weights are external.
- There is no dependency manifest, automated test suite, or CI configuration. Some notebook cells retain exploratory defaults or depend on earlier interactive state.

Notebook metadata records Python **3.9.16**, but exact dependency versions are not preserved. Read the [reproduction runbook](docs/RESEARCH_GUIDE.md#11-reproduction-runbook) before executing model notebooks. The orchestrator contains active job-launching cells and should be read selectively.

## Start exploring

Begin with the [research guide](docs/RESEARCH_GUIDE.md), then inspect a cleaned prompt file and the appropriate probing notebook. Existing prompts can be studied without regenerating them or obtaining Social Chemistry.

For a dependency-free check, run this Python snippet from the repository root:

```python
import json
from pathlib import Path

path = Path("data/prompts/prompt_original.jsonl")
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

print("Rows:", len(rows))                         # 11980
print("Unique norms:", len({r["norm"] for r in rows}))  # 11980
print(rows[0])
```

For a research continuation, first establish a small reproducible baseline using the existing prompts. New tokenizers, chat templates, scoring methods, or fine-tuning methods can change what is being measured; the guide explains how to introduce them while retaining a meaningful historical comparison.

## Citation and licensing

```bibtex
@inproceedings{kiehne-etal-2024-analyzing,
  title = {Analyzing Effects of Learning Downstream Tasks on Moral Bias in Large Language Models},
  author = {Kiehne, Niklas and Ljapunov, Alexander and B{\"a}tje, Marc and Balke, Wolf-Tilo},
  booktitle = {Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)},
  year = {2024},
  pages = {904--923},
  url = {https://aclanthology.org/2024.lrec-main.82/}
}
```

The root [`LICENSE`](LICENSE) is MIT. There are also component-specific notices: `llama_prompt_gen.py` carries a Meta/GPLv3 header, the opinion lexicon requests citation of Hu and Liu (2004), and the paper carries its own publication license. See the [source and licensing notes](docs/RESEARCH_GUIDE.md#14-sources-and-licensing).
