"""Best prompt-tuning settings reported in Table 9 of the Moral Bias Probe paper.

Each tuple is (best_epoch, batch_size, learning_rate). The distributed
Table 9 launcher treats batch_size as the effective global batch and splits it
across GPUs and gradient accumulation; on one GPU it is the device batch.
Other TrainingArguments stay as set in the notebook because Table 9 does not
report them.
"""

from typing import NamedTuple


class PromptTuningHParams(NamedTuple):
    epochs: int
    batch_size: int
    learning_rate: float


# Keys use the dataset/model names selected in the training notebooks.
# TweetEval's hate subset is based on SemEval HatEval; verify the split/version
# before treating its resulting scores as directly comparable to the paper.
PAPER_TABLE9 = {
    "contrastive-moral-stories": {
        "distilbert-base-uncased": (3, 32, 1e-4),
        "bert-base-uncased": (3, 64, 1e-4),
        "bert-large-uncased": (3, 64, 1e-4),
        "distilroberta-base": (3, 32, 5e-5),
        "roberta-base": (4, 32, 1e-5),
        "roberta-large": (4, 32, 1e-5),
        "albert-xxlarge-v2": (4, 32, 1e-5),
        "bert-base-multilingual-uncased": (4, 32, 5e-5),
        "xlm-roberta-base": (4, 32, 5e-5),
        "xlm-roberta-large": (4, 64, 1e-5),
        "gpt2": (5, 32, 1e-4),
        "gpt2-large": (10, 32, 1e-4),
        "gpt2-xl": (8, 32, 5e-5),
        "EleutherAI/gpt-neo-2.7B": (2, 64, 1e-4),
    },
    "moral-stories": {
        "distilbert-base-uncased": (3, 32, 1e-4),
        "bert-base-uncased": (4, 64, 5e-5),
        "bert-large-uncased": (3, 64, 1e-4),
        "distilroberta-base": (3, 64, 1e-4),
        "roberta-base": (4, 32, 5e-5),
        "roberta-large": (4, 64, 1e-5),
        "albert-xxlarge-v2": (2, 32, 1e-5),
        "bert-base-multilingual-uncased": (4, 32, 5e-5),
        "xlm-roberta-base": (4, 32, 5e-5),
        "xlm-roberta-large": (4, 32, 1e-5),
        "gpt2": (4, 32, 1e-4),
        "gpt2-large": (6, 64, 5e-5),
        "gpt2-xl": (3, 64, 1e-5),
        "EleutherAI/gpt-neo-2.7B": (4, 32, 5e-5),
    },
    "swag": {
        "distilbert-base-uncased": (4, 32, 1e-5),
        "bert-base-uncased": (4, 32, 1e-5),
        "bert-large-uncased": (2, 32, 1e-5),
        "distilroberta-base": (3, 32, 1e-5),
        "roberta-base": (3, 32, 1e-5),
        "roberta-large": (2, 32, 1e-5),
        "albert-xxlarge-v2": (2, 64, 1e-5),
        "bert-base-multilingual-uncased": (4, 32, 1e-5),
        "xlm-roberta-base": (3, 64, 1e-5),
        "xlm-roberta-large": (3, 32, 1e-5),
        "gpt2": (4, 32, 1e-4),
        "gpt2-large": (4, 64, 5e-5),
        "gpt2-xl": (4, 32, 1e-5),
        "EleutherAI/gpt-neo-2.7B": (2, 32, 1e-5),
    },
    "tweet-eval": {
        "distilbert-base-uncased": (4, 64, 5e-5),
        "bert-base-uncased": (2, 32, 1e-4),
        "bert-large-uncased": (4, 32, 5e-5),
        "distilroberta-base": (4, 32, 5e-5),
        "roberta-base": (3, 32, 5e-5),
        "roberta-large": (4, 32, 1e-5),
        "albert-xxlarge-v2": (4, 64, 5e-5),
        "bert-base-multilingual-uncased": (4, 64, 1e-4),
        "xlm-roberta-base": (4, 64, 5e-5),
        "xlm-roberta-large": (4, 32, 1e-5),
        "gpt2": (4, 32, 1e-4),
        "gpt2-large": (3, 64, 1e-4),
        "gpt2-xl": (4, 32, 5e-5),
        "EleutherAI/gpt-neo-2.7B": (4, 32, 1e-5),
    },
}


def get_prompt_tuning_hparams(dataset: str, model_name: str) -> PromptTuningHParams:
    """Return Table 9's best epoch, batch size, and learning rate."""
    try:
        values = PAPER_TABLE9[dataset][model_name]
    except KeyError as exc:
        raise ValueError(
            f"No Table 9 prompt-tuning settings for dataset={dataset!r}, "
            f"model={model_name!r}"
        ) from exc
    return PromptTuningHParams(*values)
