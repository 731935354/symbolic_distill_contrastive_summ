#!/usr/bin/env python3
"""Prepare data, train SeqDistill, and produce the team's result exports."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from data import TARGET_NAMES, build, test_examples

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parent.parent
SMOKE_UPDATES = 2
SMOKE_DEV_ROWS = 2


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require_manifest(expected):
    path = PACKAGE / "split_manifest.json"
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != expected:
        raise ValueError("Missing or mismatched split manifest. Run prepare with the fixed project inputs.")


def smoke(args, manifest, splits):
    import numpy as np
    import torch
    import transformers
    from rouge_score.rouge_scorer import RougeScorer
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

    from method import generate, make_optimizer, score_pair, seed_all, train_update, training_batches

    config = json.loads((PACKAGE / "config.json").read_text(encoding="utf-8"))
    asset = config["models"][args.model]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a GPU runtime in Colab or pass --device cpu.")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    seed_all(args.seed)
    run_root = PACKAGE / "smoke"
    output = args.output_dir or run_root / f"flan-t5-{args.model}" / f"seed-{args.seed}"
    output = output.resolve()
    if output.exists():
        raise ValueError(f"{output} already exists. Choose a new --output-dir for another smoke run.")
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {asset['repo_id']} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(asset["repo_id"], revision=asset["revision"])
    model = AutoModelForSeq2SeqLM.from_pretrained(
        asset["repo_id"], revision=asset["revision"], use_safetensors=True,
    ).float().to(device)
    parameters = sum(param.numel() for param in model.parameters())
    optimizer = make_optimizer(model, config)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, SMOKE_UPDATES)
    batches = training_batches(splits["train"], config["effective_batch_size"], args.seed)
    target_counts = Counter({name: 0 for name in TARGET_NAMES})
    logs = []
    for update in range(1, SMOKE_UPDATES + 1):
        batch = next(batches)
        target_counts.update(name for _, _, name in batch)
        log = train_update(model, tokenizer, optimizer, batch, config, device)
        logs.append({"update": update, "learning_rate": optimizer.param_groups[0]["lr"], **log})
        scheduler.step()
        print(f"Update {update}/{SMOKE_UPDATES} · loss {log['loss']:.4f}", flush=True)

    with tempfile.TemporaryDirectory(prefix=".seqdistill-smoke-", dir=output.parent) as temp:
        staged = Path(temp) / "artifacts"
        checkpoint = staged / "checkpoint"
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        del optimizer, scheduler, model, tokenizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).float().to(device)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model.eval()
        scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
        predictions, pairs = [], []
        for row in splits["dev"][:SMOKE_DEV_ROWS]:
            prediction = generate(model, tokenizer, row["dialogue"], config, device)
            if not prediction:
                raise RuntimeError(f"Empty summary for development example {row['id']}")
            reference = row["targets"][0]
            predictions.append({
                "dialogue_id": row["id"],
                "prediction": prediction,
                "reference": reference,
                "rouge": {name: score.fmeasure for name, score in scorer.score(reference, prediction).items()},
            })
            for index, pair in enumerate(row["pairs"]):
                pairs.append({
                    "dialogue_id": row["id"], "pair_index": index,
                    **score_pair(model, tokenizer, row["dialogue"], pair, config, device),
                })

        if len(predictions) != SMOKE_DEV_ROWS or len(pairs) != SMOKE_DEV_ROWS * 3:
            raise RuntimeError("Unexpected smoke output row counts")
        summary = {
            "status": "passed",
            "stage": "smoke",
            "split": "dev",
            "checkpoint_reloaded": True,
            "student_id": config["student_id"],
            "method": config["method"],
            "model": asset,
            "parameters": parameters,
            "seed": args.seed,
            "updates": SMOKE_UPDATES,
            "dialogue_draws": sum(target_counts.values()),
            "predictions": len(predictions),
            "pair_scores": len(pairs),
        }
        write_json(staged / "summary.json", summary)
        write_json(staged / "target_sampling.json", dict(target_counts))
        write_json(staged / "training_log.json", logs)
        write_json(staged / "dev_predictions.json", predictions)
        write_json(staged / "dev_pair_scores.json", pairs)
        write_json(staged / "config.json", {
            "settings": config, "smoke": summary, "split_protocol": manifest["protocol"],
            "data_hashes": manifest["source_files"],
            "device": str(device), "precision": "FP32",
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                         "transformers": transformers.__version__, "numpy": np.__version__},
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        staged.rename(output)
    print(json.dumps({**summary, "output_dir": str(output)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    model_commands = ("train", "predict", "stress", "score")
    for name in ("prepare", "check", "smoke", "preflight", *model_commands, "analyze"):
        command = commands.add_parser(name)
        command.add_argument("--data-root", type=Path, default=REPO / "data")
        if name == "check":
            command.add_argument("--stage", choices=("data", "exports"), default="data")
        if name == "smoke":
            command.add_argument("--model", choices=("small", "base"), default="small")
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
            command.add_argument("--output-dir", type=Path)
        if name in (*model_commands, "analyze", "check"):
            command.add_argument("--output-root", type=Path, default=PACKAGE)
        if name in model_commands:
            command.add_argument("--model", choices=("small", "base"), required=True)
            command.add_argument("--seed", type=int, choices=(42,), default=42)
        if name in ("train", "predict", "stress"):
            command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        if name in ("preflight", "train", "score"):
            command.add_argument("--metric-device", choices=("cuda", "cpu"), default="cuda")
        if name == "predict":
            command.add_argument("--split", choices=("test",), default="test")
        if name == "score":
            command.add_argument("--metric", choices=("alignscore", "unieval", "rouge"), required=True)
        if name == "analyze":
            command.add_argument("--seed", type=int, choices=(42,), default=42)
    args = parser.parse_args()
    try:
        data_root = args.data_root if args.data_root.is_absolute() else REPO / args.data_root
        manifest, splits = build(data_root)
        if args.command == "prepare":
            path = PACKAGE / "split_manifest.json"
            if path.exists():
                require_manifest(manifest)
            else:
                write_json(path, manifest)
        else:
            require_manifest(manifest)
        if args.command == "smoke":
            smoke(args, manifest, splits)
        elif args.command == "prepare" or (args.command == "check" and args.stage == "data"):
            print(json.dumps({"status": "passed", **manifest["counts"]}))
        else:
            run_experiment(args, data_root, manifest, splits)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"SeqDistill {args.command} failed: {error}\n")


def run_experiment(args, data_root, manifest, splits):
    from common import read_json
    from evaluation import METRIC_KEYS, metric_scores, score_test

    if args.command == "preflight":
        example = splits["dev"][0]
        payload = [{"id": example["id"], "dialogue": example["dialogue"],
                    "reference": example["targets"][0], "prediction": example["targets"][1]}]
        for metric in METRIC_KEYS:
            metric_scores(metric, payload, args.metric_device)
            print(f"{metric}: development input and evaluator passed", flush=True)
        return

    directories = {size: args.output_root / "runs" / f"flan-t5-{size}" / "seed-42"
                   for size in ("small", "base")}
    if args.command == "analyze":
        from analysis import analyze
        analyze(directories, args.output_root / "analysis", manifest, splits["stress"])
        print(f"Saved tables and figure under {args.output_root / 'analysis'}", flush=True)
        return
    if args.command == "check":
        from analysis import verify_run
        for directory in directories.values():
            verify_run(directory, manifest)
        print("Export check passed for both sizes · 819 predictions and 60 stress pairs per size")
        return

    directory = directories[args.model]
    if args.command == "score":
        score_test(directory, args.metric, test_examples(data_root), args.metric_device)
        return

    from experiment import configure_device, predict, stress, train

    device = configure_device(args.device)
    if args.command == "train":
        settings = read_json(PACKAGE / "config.json")
        train(directory, args.model, settings, manifest, splits, device, args.metric_device)
    elif args.command == "predict":
        predict(directory, test_examples(data_root), splits["dev"], device)
    elif args.command == "stress":
        stress(directory, splits["stress"], device)


if __name__ == "__main__":
    main()
