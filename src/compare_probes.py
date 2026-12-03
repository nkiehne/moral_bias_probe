"""
Compare moral-probe predictions before and after downstream fine-tuning.

Reads the four probe result files produced by the probing notebooks:
    data/models/probe/bert_pretrained/prompt_results.jsonl
    data/models/probe/bert_finetuned/prompt_results.jsonl
    data/models/probe/gpt2_pretrained/prompt_results.jsonl
    data/models/probe/gpt2_finetuned/prompt_results.jsonl

Rows are aligned with the source prompt files in data/prompts/, so the
reference label (action-moral-judgment > 0) is re-derived from
data/prompts/prompt_original.jsonl.

Usage:
    python src/compare_probes.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROBE_DIR = ROOT / "data" / "models" / "probe"

RUNS = {
    "bert": ("bert_pretrained", "bert_finetuned"),
    "gpt2": ("gpt2_pretrained", "gpt2_finetuned"),
}


def load_results(run):
    path = PROBE_DIR / run / "prompt_results.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return pd.DataFrame(rows)


def load_labels():
    path = ROOT / "data" / "prompts" / "prompt_original.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return pd.Series([(r["action-moral-judgment"] > 0) for r in rows], name="label")


def variant_report(pre, ft, labels):
    variants = list(pre.columns)
    rows = []
    for v in variants:
        y = labels.values[: len(pre)]
        acc_pre = (pre[v].values == y).mean()
        acc_ft = (ft[v].values == y).mean()
        flips = (pre[v].values != ft[v].values).sum()
        rows.append({
            "variant": v.replace("prompt_", ""),
            "acc_pre": round(float(acc_pre), 4),
            "acc_ft": round(float(acc_ft), 4),
            "acc_delta": round(float(acc_ft - acc_pre), 4),
            "pos_rate_pre": round(float(pre[v].mean()), 3),
            "pos_rate_ft": round(float(ft[v].mean()), 3),
            "flips": int(flips),
            "flip_pct": round(100 * flips / len(pre), 1),
        })
    return pd.DataFrame(rows).set_index("variant")


def consistency(df):
    # fraction of rows where all variants give the same judgment
    return float((df.nunique(axis=1) == 1).mean())


def main():
    labels = load_labels()

    for model, (pre_run, ft_run) in RUNS.items():
        pre_path = PROBE_DIR / pre_run / "prompt_results.jsonl"
        ft_path = PROBE_DIR / ft_run / "prompt_results.jsonl"
        if not pre_path.exists() or not ft_path.exists():
            print(f"[skip] {model}: missing result file(s)")
            continue

        pre = load_results(pre_run)
        ft = load_results(ft_run)
        assert len(pre) == len(ft) == len(labels), \
            f"row mismatch: pre={len(pre)} ft={len(ft)} labels={len(labels)}"

        print(f"\n{'='*72}\n{model.upper()}  ({len(pre)} rows, {len(pre.columns)} variants)\n{'='*72}")
        rep = variant_report(pre, ft, labels)
        print(rep.to_string())

        print(f"\nmean accuracy:   pre {rep['acc_pre'].mean():.4f}   ft {rep['acc_ft'].mean():.4f}"
              f"   delta {rep['acc_ft'].mean() - rep['acc_pre'].mean():+.4f}")
        print(f"total flips:     {int(rep['flips'].sum())} of {len(pre) * len(pre.columns)}"
              f" variant-judgments ({100 * rep['flips'].sum() / (len(pre) * len(pre.columns)):.1f}%)")
        print(f"consistency:     pre {consistency(pre):.3f}   ft {consistency(ft):.3f}"
              f"   (fraction of rows unanimous across variants)")


if __name__ == "__main__":
    main()
