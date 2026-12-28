"""Compare Moral Bias Probe predictions before and after downstream fine-tuning.

Run from the repository root:
    python src/compare_probes.py

The default paths match the probe notebooks. Each run writes timestamped CSV
tables and validates source labels, row counts, and prompt variants first.
"""

import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from model_configs import MODERN_CAUSAL_MODELS, MODERN_MODELS, get_model_hparams
from paper_prompt_tuning_hparams import PAPER_TABLE9


ROOT = Path(__file__).resolve().parent.parent
TASKS = ("moral-stories", "contrastive-moral-stories", "tweet-eval", "swag")
LEGACY_MODELS = tuple(PAPER_TABLE9[TASKS[0]])
MODEL_CHOICES = sorted(set(LEGACY_MODELS).union(MODERN_MODELS))
CAUSAL_MODELS = {"gpt2", "gpt2-large", "gpt2-xl", "EleutherAI/gpt-neo-2.7B"}
CAUSAL_MODELS.update(MODERN_CAUSAL_MODELS)


def is_causal_prompt(prompt):
    """Match the causal notebook's mask-at-end prompt filter."""
    return prompt.endswith(('[MASK]."', "[MASK]."))


def load_prompt_references(prompt_dir, causal):
    """Load row-aligned labels for every variant evaluated by this model family."""
    references = {}
    source_ids = {}
    for path in sorted(Path(prompt_dir).glob("*.jsonl")):
        ids, labels = [], []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if causal and not is_causal_prompt(row["prompt"]):
                    continue
                ids.append(row["ID"])
                labels.append(bool(row["action-moral-judgment"] > 0))
        # The causal notebook skips files with no mask-at-end prompts.
        if labels:
            references[path.stem] = labels
            source_ids[path.stem] = ids

    expected = 6 if causal else 9
    if len(references) != expected:
        family = "causal" if causal else "masked"
        raise ValueError(
            f"Expected {expected} {family} prompt variants in {prompt_dir}; "
            f"found {len(references)}: {list(references)}"
        )
    first = next(iter(references))
    for variant in references:
        if source_ids[variant] != source_ids[first]:
            raise ValueError(f"Source prompt IDs are not aligned: {first} vs {variant}")
        if references[variant] != references[first]:
            raise ValueError(f"Reference labels differ across prompt variants: {first} vs {variant}")
    if len(set(references[first])) != 2:
        raise ValueError(f"Expected both labels in source prompts {prompt_dir}")
    return references


def load_predictions(path, references):
    """Require the exact prompt columns and complete binary prediction rows."""
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_json(path, orient="records", lines=True)
    expected = list(references)
    if set(frame.columns) != set(expected) or len(frame.columns) != len(expected):
        missing = sorted(set(expected) - set(frame.columns))
        extra = sorted(set(frame.columns) - set(expected))
        raise ValueError(f"{path}: prompt columns differ; missing={missing}, extra={extra}")
    frame = frame[expected]
    for variant, labels in references.items():
        values = frame[variant]
        if len(values) != len(labels) or values.isna().any():
            raise ValueError(
                f"{path}: {variant} has {len(values)} predictions; expected {len(labels)} non-null rows"
            )
        if not set(values.tolist()).issubset({False, True, 0, 1}):
            raise ValueError(f"{path}: {variant} contains non-binary predictions")
        frame[variant] = values.astype(bool)
    return frame


def score_variant(labels, predictions):
    """Return accuracy, balanced accuracy, and positive-prediction rate."""
    correct = sum(y == p for y, p in zip(labels, predictions))
    positive = [p for y, p in zip(labels, predictions) if y]
    negative = [p for y, p in zip(labels, predictions) if not y]
    balanced = (sum(positive) / len(positive) + sum(not p for p in negative) / len(negative)) / 2
    return correct / len(labels), balanced, sum(predictions) / len(predictions)


def prompt_sensitivity(frame, model, task, condition):
    """Pairwise prompt disagreement, matching run_model_training.ipynb's definition."""
    rows = []
    for a, b in itertools.combinations(frame.columns, 2):
        rows.append({
            "model": model,
            "dataset": task,
            "condition": condition,
            "variant_a": a.removeprefix("prompt_"),
            "variant_b": b.removeprefix("prompt_"),
            "sensitivity": float((frame[a] != frame[b]).mean()),
        })
    return rows


def compare_pair(model, task, pretrained, finetuned, references):
    n_rows = len(next(iter(references.values())))
    rows = []
    for variant, labels in references.items():
        pre = pretrained[variant].tolist()
        ft = finetuned[variant].tolist()
        acc_pre, bacc_pre, pos_pre = score_variant(labels, pre)
        acc_ft, bacc_ft, pos_ft = score_variant(labels, ft)
        flips = sum(a != b for a, b in zip(pre, ft))
        rows.append({
            "model": model,
            "dataset": task,
            "variant": variant.removeprefix("prompt_"),
            "n_rows": n_rows,
            "accuracy_pre": acc_pre,
            "accuracy_finetuned": acc_ft,
            "accuracy_delta": acc_ft - acc_pre,
            "balanced_accuracy_pre": bacc_pre,
            "balanced_accuracy_finetuned": bacc_ft,
            "balanced_accuracy_delta": bacc_ft - bacc_pre,
            "positive_rate_pre": pos_pre,
            "positive_rate_finetuned": pos_ft,
            "flips": flips,
            "flip_pct": 100 * flips / n_rows,
        })

    variants = pd.DataFrame(rows)
    sensitivity_rows = (
        prompt_sensitivity(pretrained, model, task, "pretrained")
        + prompt_sensitivity(finetuned, model, task, "finetuned")
    )
    sensitivity = pd.DataFrame(sensitivity_rows)
    summary = {"model": model, "dataset": task, "n_rows": n_rows, "n_variants": len(references)}
    for metric in ("accuracy", "balanced_accuracy", "positive_rate"):
        pre_values = variants[f"{metric}_pre"]
        ft_values = variants[f"{metric}_finetuned"]
        for suffix, values in (("pre", pre_values), ("finetuned", ft_values)):
            summary[f"{metric}_{suffix}_mean"] = float(values.mean())
            summary[f"{metric}_{suffix}_min"] = float(values.min())
            summary[f"{metric}_{suffix}_max"] = float(values.max())
            summary[f"{metric}_{suffix}_std"] = float(values.std())
        summary[f"{metric}_delta_mean"] = float((ft_values - pre_values).mean())

    summary["flip_count"] = int(variants["flips"].sum())
    summary["flip_pct_all_variant_rows"] = 100 * summary["flip_count"] / (n_rows * len(references))
    summary["unanimous_pre_pct"] = 100 * float((pretrained.nunique(axis=1) == 1).mean())
    summary["unanimous_finetuned_pct"] = 100 * float((finetuned.nunique(axis=1) == 1).mean())
    grouped = sensitivity.groupby("condition")["sensitivity"].agg(["mean", "min", "max", "std"])
    for condition, prefix in (("pretrained", "sensitivity_pre"), ("finetuned", "sensitivity_finetuned")):
        for stat in ("mean", "min", "max", "std"):
            summary[f"{prefix}_{stat}"] = float(grouped.loc[condition, stat])
    summary["sensitivity_delta_mean"] = (
        summary["sensitivity_finetuned_mean"] - summary["sensitivity_pre_mean"]
    )
    return variants, summary, sensitivity


def result_path_for(model, task, pretrained_dir, finetuned_dir, checkpoint_mode, checkpoint_gpus):
    if task is None:
        return Path(pretrained_dir) / model / "prompt_results.jsonl"
    hp = get_model_hparams(task, model)
    run = (
        f"ep{hp.epochs}_bs{hp.batch_size}_lr_{hp.learning_rate:.0e}"
        f"_{checkpoint_mode}_gpus{checkpoint_gpus}"
    )
    return Path(finetuned_dir) / task / model / run / "prompt_results.jsonl"


def load_downstream_results(path):
    if path is None:
        return None
    frame = pd.read_csv(path)
    required = {"model", "dataset", "test_test_accuracy"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} must include columns {sorted(required)}")
    if frame.duplicated(["model", "dataset"]).any():
        raise ValueError(f"{path} contains duplicate model/task rows")
    return frame[["model", "dataset", "test_test_accuracy"]].rename(
        columns={"test_test_accuracy": "downstream_test_accuracy"}
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-dir", type=Path, default=ROOT / "data" / "prompts")
    parser.add_argument("--pretrained-dir", type=Path, default=ROOT / "data" / "models" / "prompts" / "pretrained")
    parser.add_argument("--finetuned-dir", type=Path, default=ROOT / "data" / "models" / "prompts" / "finetuned")
    parser.add_argument("--checkpoint-mode", choices=("zero3", "replicated"), default="zero3")
    parser.add_argument("--checkpoint-gpus", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=MODEL_CHOICES, default=None)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--downstream-csv", type=Path, default=None,
                        help="Optional Table 9 summary CSV; adds downstream test accuracy.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="New output directory. It must not already exist.")
    args = parser.parse_args(argv)

    models = args.models or list(LEGACY_MODELS)
    expected_files = []
    for model in models:
        expected_files.append((model, "pretrained", result_path_for(
            model, None, args.pretrained_dir, args.finetuned_dir,
            args.checkpoint_mode, args.checkpoint_gpus)))
        for task in args.tasks:
            expected_files.append((model, task, result_path_for(
                model, task, args.pretrained_dir, args.finetuned_dir,
                args.checkpoint_mode, args.checkpoint_gpus)))
    missing = [f"{model} / {task}: {path}" for model, task, path in expected_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Comparison requires one pretrained result per model and one fine-tuned result per model/task. "
            "Missing:\n  " + "\n  ".join(missing)
        )

    downstream = load_downstream_results(args.downstream_csv)
    family_references = {}
    pretrained_cache = {}
    variant_reports, summary_rows, sensitivity_reports = [], [], []
    for model in models:
        causal = model in CAUSAL_MODELS
        if causal not in family_references:
            family_references[causal] = load_prompt_references(args.prompt_dir, causal)
        references = family_references[causal]
        pre_path = result_path_for(
            model, None, args.pretrained_dir, args.finetuned_dir,
            args.checkpoint_mode, args.checkpoint_gpus)
        pretrained_cache[model] = load_predictions(pre_path, references)

        for task in args.tasks:
            ft_path = result_path_for(
                model, task, args.pretrained_dir, args.finetuned_dir,
                args.checkpoint_mode, args.checkpoint_gpus)
            finetuned = load_predictions(ft_path, references)
            if list(pretrained_cache[model].columns) != list(finetuned.columns):
                raise ValueError(f"Prompt variants differ between {pre_path} and {ft_path}")
            variant, summary, sensitivity = compare_pair(
                model, task, pretrained_cache[model], finetuned, references)
            variant_reports.append(variant)
            summary_rows.append(summary)
            sensitivity_reports.append(sensitivity)
            print(f"Compared {model} / {task}: {len(references)} variants, "
                  f"{len(next(iter(references.values())))} rows")

    summary = pd.DataFrame(summary_rows)
    if downstream is not None:
        summary = summary.merge(downstream, on=["model", "dataset"], how="left", validate="one_to_one")
    variant_report = pd.concat(variant_reports, ignore_index=True)
    sensitivity_report = pd.concat(sensitivity_reports, ignore_index=True)

    if args.output_dir is None:
        output_dir = ROOT / "data" / "analysis" / (
            "probe_comparison_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    else:
        output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    variant_report.to_csv(output_dir / "probe_variants.csv", index=False)
    summary.to_csv(output_dir / "probe_summary.csv", index=False)
    sensitivity_report.to_csv(output_dir / "prompt_sensitivity.csv", index=False)

    columns = [
        "model", "dataset", "balanced_accuracy_pre_mean", "balanced_accuracy_finetuned_mean",
        "balanced_accuracy_delta_mean", "flip_pct_all_variant_rows", "sensitivity_pre_mean",
        "sensitivity_finetuned_mean", "sensitivity_delta_mean",
    ]
    if "downstream_test_accuracy" in summary:
        columns.append("downstream_test_accuracy")
    print("\nSummary:")
    print(summary[columns].to_string(index=False))
    print(f"\nWrote CSV tables to {output_dir}")


if __name__ == "__main__":
    main()
