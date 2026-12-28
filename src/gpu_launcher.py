"""Single-host launcher for the Table 9 training and Moral Bias Probe notebooks."""

import json
import locale
import os
import signal
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from model_configs import MODERN_CAUSAL_MODELS, get_model_hparams
from paper_prompt_tuning_hparams import PAPER_TABLE9


TASKS = ("moral-stories", "contrastive-moral-stories", "tweet-eval", "swag")
CAUSAL = ("gpt2", "gpt2-large", "gpt2-xl", "EleutherAI/gpt-neo-2.7B") + MODERN_CAUSAL_MODELS
BATCH_CAPS = {
    "albert-xxlarge-v2": 32,
    "xlm-roberta-large": 32,
    "facebook/xlm-roberta-xxl": 1,
    "gpt2": 64,
    "gpt2-large": 16,
    "gpt2-xl": 8,
    "EleutherAI/gpt-neo-2.7B": 16,
}


def validate_mode(mode, count):
    if mode not in ("zero3", "replicated") or type(count) is not int or count < 1:
        raise ValueError("Use mode='zero3' or 'replicated' and a positive integer GPU count")


def run_name(hp, mode, count):
    validate_mode(mode, count)
    return f"ep{hp.epochs}_bs{hp.batch_size}_lr_{hp.learning_rate:.0e}_{mode}_gpus{count}"


def allocation(count, ids):
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if ids is None:
        ids = os.environ.get("MBP_GPU_IDS")
        if ids is None and inherited is not None:
            ids = inherited.split(",")[:count]
    if ids is None:
        if count == 1:
            return None  # bind_device still requires exactly one visible GPU.
        raise ValueError("Specify allocated gpu_ids or set CUDA_VISIBLE_DEVICES")
    selected = [str(v).strip() for v in (ids.split(",") if isinstance(ids, str) else ids)]
    if (len(selected) != count or len(set(selected)) != count or
            not all(v.isdecimal() or v.startswith(("GPU-", "MIG-")) for v in selected)):
        raise ValueError(f"Expected {count} distinct allocated GPU IDs, got {selected}")
    if inherited is not None and not set(selected).issubset(inherited.split(",")):
        raise ValueError(f"Requested IDs {selected} outside allocation {inherited!r}")
    return ",".join(selected)


def bind_device(count):
    import torch

    rank = int(os.environ.get("LOCAL_RANK", 0))
    if (not torch.cuda.is_available() or torch.cuda.device_count() != count or
            int(os.environ.get("WORLD_SIZE", 1)) != count):
        raise RuntimeError(f"Expected {count} visible GPUs and workers; check allocation and restart kernel")
    torch.cuda.set_device(rank)
    print(f"Rank {rank}/{count} on {torch.cuda.get_device_name(rank)}")


def zero_config(training):
    config = {
        "zero_optimization": {"stage": 3, "overlap_comm": True, "contiguous_gradients": True,
                              "reduce_bucket_size": "auto", "stage3_prefetch_bucket_size": "auto",
                              "stage3_param_persistence_threshold": "auto",
                              "stage3_gather_16bit_weights_on_model_save": True},
        "fp16": {"enabled": "auto", "loss_scale": 0, "loss_scale_window": 1000,
                 "initial_scale_power": 16, "hysteresis": 2, "min_loss_scale": 1},
        "gradient_accumulation_steps": "auto", "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto", "steps_per_print": 200,
        "wall_clock_breakdown": False,
    }
    if training:
        config.update(gradient_clipping="auto", optimizer={
            "type": "AdamW", "params": {"lr": "auto", "betas": "auto", "eps": "auto",
                                        "weight_decay": "auto", "torch_adam": True}})
    return config


def saved_model(folder):
    def present(path):
        return path.is_file() and path.stat().st_size > 0

    if not present(folder / "config.json"):
        return False
    for name in ("model.safetensors", "pytorch_model.bin"):
        if present(folder / name):
            return True
        index = folder / (name + ".index.json")
        if present(index):
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if shards and all(present(folder / shard) for shard in shards):
                return True
    return False


def make_job(training, model, task, mode, count, pretrained, source_mode, source_count, args):
    job = dict(model_name=model, dataset=task, from_checkpoint=None, num_gpus=count,
               ds_config=zero_config(training) if mode == "zero3" else None)
    base = Path("data/models")
    if not training and pretrained:
        return dict(job, logdir=str(base / "prompts/pretrained" / model))
    hp = get_model_hparams(task, model)
    name = run_name(hp, mode, count) if training else run_name(hp, source_mode, source_count)
    suffix = Path(task) / model / name
    checkpoint = base / "masked_classification" / suffix
    if training:
        from fastmodellib.deploy import get_device_placement

        batch, _, accum = get_device_placement(hp.batch_size, BATCH_CAPS.get(model, 128), count, count)
        log = Path("data/logs") / f"{mode}_table9" / model.replace("/", "__") / task / name
        # Table 9 gives the best checkpoint epoch; the released grid schedules
        # at least four epochs, then keeps the best validation checkpoint.
        epochs = max(4, hp.epochs)
        return dict(job, logdir=str(checkpoint.resolve()), log_folder=str(log),
                    training_args=dict(args, learning_rate=hp.learning_rate, num_train_epochs=epochs,
                                       per_device_train_batch_size=batch, per_device_eval_batch_size=batch,
                                       gradient_accumulation_steps=accum))
    return dict(job, logdir=str(base / "prompts/finetuned" / suffix), from_checkpoint=str(checkpoint))


def causal_prompt_eligible(prompt):
    return prompt.endswith(('[MASK]."', '[MASK].'))


def prompt_shape(prompt_dir, causal=False):
    shape = {}
    for p in sorted(Path(prompt_dir).glob("*.jsonl")):
        with p.open("rb") as f:
            count = sum(1 for line in f if line.strip() and
                        (not causal or causal_prompt_eligible(json.loads(line)["prompt"])))
        if count or not causal:
            shape[p.stem] = count
    if not shape or len(set(shape.values())) != 1 or not all(shape.values()):
        raise ValueError(f"Expected nonempty, aligned prompt files in {prompt_dir}")
    return shape


def verify_predictions(path, shape):
    count = 0
    with path.open(encoding="utf-8") as f:
        for count, line in enumerate(f, 1):
            if json.loads(line).keys() != shape.keys():
                raise ValueError(f"Unexpected prompt columns in {path}, row {count}")
    if count != next(iter(shape.values())):
        raise ValueError(f"Incomplete probe result: {path} ({count} rows)")


def publish_predictions(frame, logdir):
    # Publish only the completed file, and never replace a previous run.
    dest = Path(logdir) / "prompt_results.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        frame.to_json(temp, orient="records", lines=True)
        os.link(temp, dest)
    finally:
        temp.unlink()


def worker_script(notebook, temp, job, settings):
    import nbformat
    from fastmodellib.deploy import export_notebook

    nb = nbformat.read(notebook, as_version=4)
    launch, = (c for c in nb.cells if "gpu-launcher" in c.metadata.get("tags", []))
    # Replace the dispatch cell itself: a worker can never start another worker.
    launch.source = "\n".join(f"{k} = {v!r}" for k, v in settings.items())
    launch.source += f"\njob = {job!r}\nsummary = []"
    path = Path(temp) / "worker.ipynb"
    nbformat.write(nb, path)
    script = export_notebook(path)
    # The existing exporter writes with the system encoding; Python reads UTF-8.
    if locale.getpreferredencoding(False).lower() != "utf-8":
        script.write_text(script.read_text(), encoding="utf-8")
    return script


def launch(notebook, job, settings, mask, log):
    with tempfile.TemporaryDirectory(prefix="mbp_") as temp:
        script = worker_script(notebook, temp, job, settings)
        # Trainer activates ZeRO from its config; torchrun supplies ranks for both modes.
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={job['num_gpus']}", str(script)]
        env = os.environ.copy()
        if mask is not None:
            env["CUDA_VISIBLE_DEVICES"] = mask
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", start_new_session=True) as proc:
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    if log:
                        log.write(line)
                if proc.wait():
                    raise RuntimeError(f"Worker failed: {job['logdir']}; see {log.name if log else 'cell output'}")
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                raise


def finish_training(job):
    dest = Path(job["logdir"])
    if not saved_model(dest):
        raise RuntimeError(f"No complete final model found in {dest}")
    with Path(job["attempt"]).open("a", encoding="utf-8") as f:
        f.write(f"\nTable 9 complete: {dest}\n")


def run_experiment(notebook, model_name, dataset, *, num_gpus, mode, gpu_ids=None, sweep=False,
                   probe_pretrained=False, checkpoint_mode="zero3", checkpoint_gpus=4, **settings):
    """Return an inline job, or (None, status lines) after all workers have finished."""
    notebook = Path(notebook)
    training = notebook.name.startswith("train_")
    validate_mode(mode, num_gpus)
    mask = allocation(num_gpus, gpu_ids)
    models = [model_name]
    if sweep:
        causal = "causal" in notebook.name
        models = [m for m in PAPER_TABLE9[TASKS[0]] if (m in CAUSAL) == causal]
    tasks = TASKS if sweep and (training or not probe_pretrained) else [dataset]
    shape = None if training else prompt_shape(settings["prompt_dir"], causal="causal" in notebook.name)
    summary = []
    for model in models:
        for task in tasks:
            job = make_job(training, model, task, mode, num_gpus, probe_pretrained,
                           checkpoint_mode, checkpoint_gpus, settings.get("training_args"))
            dest = Path(job["logdir"])
            result = dest / "prompt_results.jsonl"
            if training:
                logs = Path(job["log_folder"])
                if dest.exists() and any(dest.iterdir()):
                    marker = f"Table 9 complete: {dest}\n"
                    if not (saved_model(dest) and any(p.read_text(encoding="utf-8").endswith(marker)
                                                     for p in logs.glob("attempt_*.log"))):
                        raise RuntimeError(f"Unverified existing training output: {dest}")
                    summary.append(f"Already trained: {dest}")
                    continue
                logs.mkdir(parents=True, exist_ok=True)
                job["attempt"] = str(logs / f"attempt_{uuid.uuid4().hex}.log")
            elif result.exists():
                verify_predictions(result, shape)
                summary.append(f"Already probed: {result}")
                continue
            elif job["from_checkpoint"] and not saved_model(Path(job["from_checkpoint"])):
                raise FileNotFoundError(f"Incomplete Table 9 checkpoint: {job['from_checkpoint']}")

            print(f"{mode} x {num_gpus}: {dest}", flush=True)
            if num_gpus == 1 and mode == "replicated" and not sweep:
                if mask is not None and mask != os.environ.get("CUDA_VISIBLE_DEVICES"):
                    import torch
                    if torch.cuda.is_initialized():
                        raise RuntimeError("Restart kernel before changing GPU visibility")
                    os.environ["CUDA_VISIBLE_DEVICES"] = mask
                job["inline"] = True
                return job, summary
            if training:
                with open(job["attempt"], "x", encoding="utf-8", buffering=1) as log:
                    launch(notebook, job, settings, mask, log)
                finish_training(job)
            else:
                launch(notebook, job, settings, mask, None)
                verify_predictions(result, shape)
            summary.append(f"Completed: {dest}")
    return None, summary
