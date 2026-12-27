"""Train, select, reload, and evaluate both SeqDistill sizes."""

from collections import Counter
import math
from pathlib import Path
import shutil
from statistics import mean
import tempfile
from time import perf_counter

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from common import (PACKAGE, read_json, read_jsonl, sha256, software, source_provenance,
                    write_json, write_jsonl)
from data import TARGET_NAMES
from evaluation import metric_scores, score_stress
from method import generate_details, make_optimizer, seed_all, train_update, training_batches


def choose_best(history):
    return min(history, key=lambda row: (-row["alignscore"], row["step"]))


def configure_device(device_name):
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Select a GPU runtime in Colab.")
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    return device


def hardware(device):
    return {
        "device": str(device), "precision": "FP32",
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "software": software(),
    }


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_memory(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def load_model(source, device, revision=None):
    options = {"revision": revision} if revision else {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForSeq2SeqLM.from_pretrained(source, use_safetensors=True, **options)
    return model.float().to(device), tokenizer


def make_config(size, settings, manifest, device, metric_device):
    asset = settings["models"][size]
    return {
        "schema_version": "rawr-results-v1", "protocol": "rawr-fast-2026-12-06",
        "student_id": "s351677", "method": "seqdistill", "seed": settings["seed"],
        "model": f"flan-t5-{size}", "run_id": f"s351677__seqdistill__flan-t5-{size}__seed42",
        "actual_seed_count": 1, "initial_checkpoint": asset,
        "tokenizer_revision": asset["revision"], "data_hashes": manifest["source_files"],
        "split_version": manifest["protocol"], "settings": settings,
        "training_hardware": hardware(device), "metric_device": metric_device,
        "training": {
            "optimizer": "AdamW", "betas": [0.9, 0.999], "epsilon": 1e-8,
            "microbatch_dialogues": 1, "gradient_accumulation": 8, "label_smoothing": 0.0,
            "warmup_updates": 0, "scheduler": "linear", "checkpoint_metric": "dev_alignscore",
            "checkpoint_tie_break": "earliest", "dialogue_sampling": "reshuffle on each pass",
            "target_sampling": "uniform over the four indexed targets with a separate seeded RNG",
        },
        "evaluator_assets": read_json(PACKAGE / "assets.lock.json"),
        "units": {"timing": "seconds", "memory": "bytes", "quality": "0–1"},
        "provenance": source_provenance(),
        "deviations": ["Fixed low-data adaptation with one seed",
                       "Transformers 4.57.3 in the training runtime for Colab compatibility"],
    }


def save_round(path, model, tokenizer, optimizer, scheduler, progress, device):
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=path.parent) as temp:
        staged = Path(temp) / "checkpoint"
        model.save_pretrained(staged, safe_serialization=True)
        tokenizer.save_pretrained(staged)
        torch.save({
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }, staged / "trainer_state.pt")
        write_json(staged / "progress.json", progress)
        staged.rename(path)


def train(directory, size, settings, manifest, splits, device, metric_device):
    directory.mkdir(parents=True, exist_ok=True)
    parameters = make_config(size, settings, manifest, device, metric_device)
    parameters_path = directory / "training_config.json"
    if parameters_path.exists():
        previous = read_json(parameters_path)
        if previous != parameters:
            raise ValueError(f"Run settings changed for {directory}. Use a separate --output-root.")
    else:
        write_json(parameters_path, parameters)
    if (directory / "config.json").exists():
        selected_checkpoint(directory)
        print(f"{size}: training is already complete", flush=True)
        return

    steps = settings["optimizer_updates"]
    each = settings["evaluate_every"]
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    candidates = sorted(path for path in checkpoints.glob("step-*") if (path / "progress.json").exists())
    latest = candidates[-1] if candidates else None
    progress = read_json(latest / "progress.json") if latest else {
        "step": 0, "history": [], "logs": [], "counts": dict.fromkeys(TARGET_NAMES, 0),
        "training_seconds": 0.0, "dev_seconds": 0.0, "training_peak_gpu_bytes": None,
    }
    initial_step = progress["step"]
    seed_all(settings["seed"])
    asset = parameters["initial_checkpoint"]
    if latest:
        model, tokenizer = load_model(latest, device)
    else:
        model, tokenizer = load_model(asset["repo_id"], device, asset["revision"])
    optimizer = make_optimizer(model, settings)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps)
    batches = training_batches(splits["train"], settings["effective_batch_size"], settings["seed"])
    if latest:
        state = torch.load(latest / "trainer_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
        for _ in range(initial_step):
            next(batches)
        print(f"{size}: resuming from update {initial_step}", flush=True)

    counts = Counter(progress["counts"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    interval_start = perf_counter()
    for step in range(initial_step + 1, steps + 1):
        batch = next(batches)
        counts.update(name for _, _, name in batch)
        learning_rate = optimizer.param_groups[0]["lr"]
        log = train_update(model, tokenizer, optimizer, batch, settings, device)
        progress["logs"].append({"step": step, "learning_rate": learning_rate, **log})
        scheduler.step()
        if step % each != 0:
            continue

        sync(device)
        start_dev = perf_counter()
        model.eval()
        dev_payload = [{
            "id": row["id"], "dialogue": row["dialogue"], "reference": row["targets"][0],
            **generate_details(model, tokenizer, row["dialogue"], settings, device),
        } for row in splits["dev"]]
        score = metric_scores("alignscore", dev_payload, metric_device)
        sync(device)
        elapsed_dev = perf_counter() - start_dev
        checkpoint = checkpoints / f"step-{step:04d}"
        value = mean(row["alignscore"] for row in score["scores"])
        progress["history"].append({
            "step": step, "alignscore": value, "n_dev": len(dev_payload),
            "seconds": elapsed_dev, "checkpoint": str(checkpoint.relative_to(directory)),
            "evaluator": score["provenance"],
            "scores": score["scores"],
        })
        best = choose_best(progress["history"])
        print(f"{size} {step}/{steps} · dev AlignScore {value:.4f} · best step {best['step']}", flush=True)
        old_peak = progress["training_peak_gpu_bytes"] or 0
        progress.update(
            step=step, counts=dict(counts),
            dev_seconds=progress["dev_seconds"] + elapsed_dev,
            training_seconds=progress["training_seconds"] + perf_counter() - interval_start,
            training_peak_gpu_bytes=max(old_peak, peak_memory(device)) if device.type == "cuda" else None,
        )
        save_round(checkpoint, model, tokenizer, optimizer, scheduler, progress, device)
        keep = {checkpoint, directory / best["checkpoint"]}
        for old in checkpoints.glob("step-*"):
            if old not in keep:
                shutil.rmtree(old)
        interval_start = perf_counter()

    best = choose_best(progress["history"])
    weights = directory / best["checkpoint"] / "model.safetensors"
    resources = {
        "training_wall_seconds": progress["training_seconds"],
        "development_seconds": progress["dev_seconds"],
        "training_timing_scope": "Includes development scoring, excludes checkpoint writes and asset loading",
        "training_peak_gpu_bytes": progress["training_peak_gpu_bytes"],
        "training_peak_gpu_reason": "not_applicable_cpu" if device.type == "cpu" else None,
        "total_parameters": sum(param.numel() for param in model.parameters()),
        "trainable_parameters": sum(param.numel() for param in model.parameters() if param.requires_grad),
        "model_weight_bytes": weights.stat().st_size,
        "optimizer_updates": steps,
    }
    write_json(directory / "training_resources.json", resources)
    write_json(directory / "dev_history.json", progress["history"])
    write_jsonl(directory / "training_log.jsonl", progress["logs"])
    write_json(directory / "target_sampling.json", progress["counts"])
    write_json(directory / "config.json", {
        **parameters, "selected_checkpoint": best["checkpoint"], "selected_update": best["step"],
        "selected_dev_alignscore": best["alignscore"], "checkpoint_sha256": sha256(weights),
    })
    print(f"{size}: selected reloadable checkpoint at step {best['step']}", flush=True)


def selected_checkpoint(directory):
    config = read_json(directory / "config.json")
    checkpoint = directory / config["selected_checkpoint"]
    if sha256(checkpoint / "model.safetensors") != config["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint no longer matches its recorded SHA-256")
    return config, checkpoint


def predict(directory, test_rows, dev_rows, device):
    config, checkpoint = selected_checkpoint(directory)
    if (directory / "generation_resources.json").exists():
        rows = read_jsonl(directory / "predictions.jsonl")
        if [row["id"] for row in rows] != [row["id"] for row in test_rows]:
            raise ValueError("Saved predictions do not match test IDs")
        print("Using saved test predictions", flush=True)
        return
    model, tokenizer = load_model(checkpoint, device)
    model.eval()
    for row in dev_rows[:4]:
        generate_details(model, tokenizer, row["dialogue"], config["settings"], device)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    predictions = []
    for index, row in enumerate(test_rows, 1):
        generated = generate_details(model, tokenizer, row["dialogue"], config["settings"], device)
        predictions.append({"run_id": config["run_id"], "id": row["id"], **generated})
        if index % 100 == 0:
            print(f"{config['model']}: generated {index}/{len(test_rows)}", flush=True)
    sync(device)
    elapsed = perf_counter() - started
    write_jsonl(directory / "predictions.jsonl", predictions)
    write_json(directory / "generation_resources.json", {
        "generation_wall_seconds": elapsed, "n_generated": len(predictions),
        "seconds_per_example": elapsed / len(predictions),
        "generated_tokens_per_second": sum(row["generated_tokens"] for row in predictions) / elapsed,
        "generation_peak_gpu_bytes": peak_memory(device),
        "generation_peak_gpu_reason": "not_applicable_cpu" if device.type == "cpu" else None,
        "generation_hardware": hardware(device), "warmup_examples": 4, "inference_batch_size": 1,
    })
    print(f"Saved {len(predictions)} test predictions", flush=True)


def stress(directory, rows, device):
    config, checkpoint = selected_checkpoint(directory)
    path = directory / "stress_scores.jsonl"
    if not path.exists():
        model, tokenizer = load_model(checkpoint, device)
        model.eval()
        results = score_stress(model, tokenizer, rows, config["settings"], device, config["run_id"])
        if any(not math.isfinite(row["gap"]) for row in results):
            raise ValueError("Non-finite stress likelihood gap")
        write_jsonl(path, results)
    print(f"Saved {len(read_jsonl(path))} stress pairs", flush=True)
