"""Official quality metrics and held-out summary-pair scoring."""

import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile

from common import (PACKAGE, QUALITY_KEYS, ordered_rows, read_json, read_jsonl,
                    sha256, write_json, write_jsonl)

METRIC_KEYS = {
    "alignscore": ("alignscore",),
    "unieval": ("unieval_coherence", "unieval_fluency", "unieval_relevance"),
    "rouge": ("rouge1", "rouge2", "rougeL"),
}
RUN_KEYS = ("schema_version", "protocol", "student_id", "method", "model", "seed", "run_id")


def metric_scores(metric, rows, device):
    python = os.environ.get("RAWR_METRIC_PYTHON", sys.executable)
    with tempfile.TemporaryDirectory(prefix="seqdistill-metric-") as directory:
        source = Path(directory) / "input.jsonl"
        destination = Path(directory) / "output.json"
        write_jsonl(source, rows)
        subprocess.run(
            [python, str(PACKAGE / "metric_worker.py"), "--metric", metric,
             "--input", str(source), "--output", str(destination), "--device", device],
            check=True,
        )
        result = read_json(destination)
    scores = ordered_rows(result["scores"], [row["id"] for row in rows])
    keys = set(METRIC_KEYS[metric])
    if any(set(row) != {"id", *keys} or
           any(not math.isfinite(row[key]) or not 0 <= row[key] <= 1 for key in keys)
           for row in scores):
        raise ValueError(f"{metric} returned invalid scores")
    return {**result, "scores": scores}


def score_test(directory, metric, test_rows, device):
    config = read_json(directory / "config.json")
    predictions_path = directory / "predictions.jsonl"
    ids = [row["id"] for row in test_rows]
    predictions = ordered_rows(read_jsonl(predictions_path), ids)
    digest = sha256(predictions_path)
    metric_path = directory / f"metric_{metric}.json"
    if not metric_path.is_file():
        payload = [{**row, "prediction": pred["prediction"]}
                   for row, pred in zip(test_rows, predictions)]
        result = metric_scores(metric, payload, device)
        write_json(metric_path, {**result, "predictions_sha256": digest})
    else:
        print(f"Using saved {metric} scores", flush=True)

    records = [{
        "id": row["id"], "run_id": config["run_id"],
        **dict.fromkeys(QUALITY_KEYS),
        "prediction_words": len(pred["prediction"].split()),
        "reference_words": len(row["reference"].split()),
    } for row, pred in zip(test_rows, predictions)]

    versions = {}
    for name in METRIC_KEYS:
        path = directory / f"metric_{name}.json"
        if path.is_file():
            saved = read_json(path)
            if saved["predictions_sha256"] != digest:
                raise ValueError(f"{name} scores do not match the saved predictions")
            for record, values in zip(records, ordered_rows(saved["scores"], ids)):
                record.update(values)
            versions[name] = saved["provenance"]

    quality = {key: mean(row[key] for row in records)
               if all(row[key] is not None for row in records) else None for key in QUALITY_KEYS}
    complete = all(value is not None for value in quality.values())
    write_jsonl(directory / "per_example_scores.jsonl", records)
    write_json(directory / "metrics.json", {
        **{key: config[key] for key in RUN_KEYS},
        "status": "complete" if complete else "incomplete",
        "n_test": len(records), "quality": quality, "metric_versions": versions,
        "units": {"quality": "0–1", "time": "seconds", "memory": "bytes"},
        "limitations": ["Low-data single-seed study", "Automatic metrics are imperfect"],
        "resources": {**read_json(directory / "training_resources.json"),
                      **read_json(directory / "generation_resources.json")},
    })
    config["evaluator_versions"] = versions
    write_json(directory / "config.json", config)
    print(f"E1 metric status: {'complete' if complete else 'incomplete'}", flush=True)


def edit_ratio(positive, negative):
    left, right = positive.split(), negative.split()
    previous = list(range(len(right) + 1))
    for index, first in enumerate(left, 1):
        current = [index]
        for offset, second in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[offset] + 1,
                               previous[offset - 1] + (first != second)))
        previous = current
    return previous[-1] / max(len(left), len(right), 1)


def score_stress(model, tokenizer, rows, settings, device, run_id):
    from method import score_pair

    records = []
    for row in rows:
        for pair_index, pair in enumerate(row["pairs"]):
            ratio = edit_ratio(*pair)
            records.append({
                "run_id": run_id, "dialogue_id": row["id"], "pair_index": pair_index,
                **score_pair(model, tokenizer, row["dialogue"], pair, settings, device),
                "positive_words": len(pair[0].split()), "negative_words": len(pair[1].split()),
                "edit_ratio": ratio,
                "edit_bin": "low" if ratio <= 0.15 else "medium" if ratio <= 0.30 else "high",
            })
    return records
