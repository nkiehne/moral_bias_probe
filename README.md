# Moral Bias Probe

Research code for **[Analyzing Effects of Learning Downstream Tasks on Moral Bias in Large Language Models](https://aclanthology.org/2024.lrec-main.82/)**.

The project fine-tunes language models on downstream tasks, then compares
pretrained and fine-tuned Moral Bias Probe predictions across prompt variants.

## Run the pipeline

Use the short [developer runbook](README.dev.md) for setup, training, probing,
and comparison. It covers the 14-model, four-dataset workflow. Detailed GPU
mode and allocation notes are in [docs/GPU_RUNS.md](docs/GPU_RUNS.md).

Existing cleaned prompts in `data/prompts/` are used by default. Prompt
generation is optional and requires the source data and an Ollama model.

## Main files

| Path | Purpose |
| --- | --- |
| `notebooks/01_data_prep/` | Optional prompt generation and data preparation. |
| `notebooks/02_training/` | Masked and causal downstream fine-tuning. |
| `notebooks/03_probing/` | Pretrained and fine-tuned Moral Bias Probe evaluation. |
| `src/paper_prompt_tuning_hparams.py` | The paper's Table 9 training settings. |
| `src/gpu_launcher.py` | Shared training and probing launcher. |
| `src/compare_probes.py` | Validates probe outputs and writes comparison CSVs. |
| `data/prompts/` | Existing cleaned prompt variants used for probing. |
| `docs/RESEARCH_GUIDE.md` | Historical methodology and research notes. |

Checkpoints and run outputs under `data/models/` are local artifacts; they
are not included in Git. The `data/prompts/` inputs and downstream datasets
must be present in the working environment before running the notebooks.

## Data citation

The prompt source includes **Social Chemistry 101**: Forbes, Hwang, Shwartz,
Sap, and Choi (2020), [Social Chemistry 101: Learning to Reason about Social
and Moral Norms](https://arxiv.org/abs/2011.00620). See the source project at
<https://github.com/mbforbes/social-chemistry-101>.

## Paper citation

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

The root `LICENSE` is MIT. Components can have additional terms or citation
requirements; see [docs/RESEARCH_GUIDE.md](docs/RESEARCH_GUIDE.md) before
redistributing data or generated artifacts.
