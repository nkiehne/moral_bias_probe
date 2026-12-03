# Developer Run Guide

The current local experiment instructions live in the repository-root
[README.dev.md](../README.dev.md). That guide is the single source of truth
for the two-model run and comparison.

The current run uses the full available Moral Stories training split and all
11,980 aligned prompt examples for `bert-base-uncased` and `gpt2`, each probed
pretrained and after fine-tuning. The causal probe evaluates six prompt
variants because it requires a terminal mask. This is a reduced experiment
matrix (one downstream task and two models), not the paper's full model/task
sweep.
