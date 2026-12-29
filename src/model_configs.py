"""Modern model IDs and aliases to existing Table 9 training settings."""

from paper_prompt_tuning_hparams import get_prompt_tuning_hparams


MODERN_MODEL_HPARAM_SOURCES = {
    "Qwen/Qwen3-8B-Base": "EleutherAI/gpt-neo-2.7B",
    "Qwen/Qwen3-14B-Base": "EleutherAI/gpt-neo-2.7B",
    "answerdotai/ModernBERT-large": "roberta-large",
}
MODERN_CAUSAL_MODELS = (
    "Qwen/Qwen3-8B-Base",
    "Qwen/Qwen3-14B-Base",
)
MODERN_MASKED_MODELS = (
    "answerdotai/ModernBERT-large",
)
MODERN_MODELS = MODERN_CAUSAL_MODELS + MODERN_MASKED_MODELS


def get_model_hparams(dataset, model_name):
    """Reuse the existing per-task profile for a modern model's closest analogue."""
    source_model = MODERN_MODEL_HPARAM_SOURCES.get(model_name, model_name)
    return get_prompt_tuning_hparams(dataset, source_model)
