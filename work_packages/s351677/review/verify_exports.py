"""Verify the saved experiment evidence without loading the model weights."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean

PACKAGE = Path(__file__).resolve().parents[1]
QUALITY = ("alignscore", "unieval_coherence", "unieval_fluency",
           "unieval_relevance", "rouge1", "rouge2", "rougeL")


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_size(size, manifest):
    package_dir = PACKAGE / "runs" / f"flan-t5-{size}" / "seed-42"
    config = read(package_dir / "config.json")
    for name, digest in config["provenance"]["package_source_sha256"].items():
        verify(sha(PACKAGE / name) == digest, f"{size}: source checksum differs for {name}")
    verify(config["data_hashes"] == manifest["source_files"], f"{size}: input checksums differ")
    source = package_dir / "training_log.jsonl"
    log = rows(source)
    verify([row["step"] for row in log] == list(range(1, 301)), f"{size}: missing training updates")
    verify(all(math.isfinite(row["loss"]) and row["gradient_norm"] > 0 for row in log),
           f"{size}: invalid training loss or gradient")
    counts = read(package_dir / "target_sampling.json")
    verify(set(counts) == {"human", "teacher_pos_0", "teacher_pos_1", "teacher_pos_2"} and
           sum(counts.values()) == 2400, f"{size}: incorrect training counts")

    history = read(package_dir / "dev_history.json")
    verify([row["step"] for row in history] == list(range(50, 301, 50)),
           f"{size}: missing development checkpoints")
    for row in history:
        verify([score["id"] for score in row["scores"]] == manifest["splits"]["dev"],
               f"{size}: checkpoint did not score the full development set")
        verify(math.isclose(mean(score["alignscore"] for score in row["scores"]), row["alignscore"]),
               f"{size}: development AlignScore does not match the recorded rows")
    best = min(history, key=lambda row: (-row["alignscore"], row["step"]))
    verify((config["selected_update"], config["selected_checkpoint"]) == (best["step"], best["checkpoint"]),
           f"{size}: selected checkpoint does not match development results")

    prediction_file = package_dir / "predictions.jsonl"
    predictions = rows(prediction_file)
    per_example = rows(package_dir / "per_example_scores.jsonl")
    verify([row["id"] for row in predictions] == [row["id"] for row in per_example] == manifest["test_ids"],
           f"{size}: prediction or metric IDs do not match test order")
    verify(all(row["prediction"].strip() for row in predictions), f"{size}: blank prediction")
    metrics = read(package_dir / "metrics.json")
    verify(metrics["status"] == "complete" and metrics["n_test"] == 819, f"{size}: incomplete metrics")
    verify(set(metrics["quality"]) == set(QUALITY), f"{size}: unexpected aggregate metrics")
    for key in QUALITY:
        verify(all(0 <= row[key] <= 1 for row in per_example), f"{size}: invalid {key}")
        verify(math.isclose(mean(row[key] for row in per_example), metrics["quality"][key]),
               f"{size}: aggregate {key} disagrees with scores")
    for metric in ("alignscore", "unieval", "rouge"):
        artifact = read(package_dir / f"metric_{metric}.json")
        verify(artifact["predictions_sha256"] == sha(prediction_file),
               f"{size}: predictions checksum differs for {metric}")
        verify([row["id"] for row in artifact["scores"]] == manifest["test_ids"],
               f"{size}: {metric} IDs do not match test order")
        verify(all(all(row[key] == expected[key] for key in row)
                   for row, expected in zip(artifact["scores"], per_example)),
               f"{size}: {metric} results differ from the merged score export")

    stress = rows(package_dir / "stress_scores.jsonl")
    expected = [(dialogue, pair) for dialogue in manifest["splits"]["stress"] for pair in range(3)]
    verify([(row["dialogue_id"], row["pair_index"]) for row in stress] == expected,
           f"{size}: skipped or reordered stress pairs")
    verify(all(math.isclose(row["positive_score"] - row["negative_score"], row["gap"], abs_tol=1e-10)
               and row["preference"] == (1.0 if row["gap"] > 1e-8 else 0.0 if row["gap"] < -1e-8 else 0.5)
               for row in stress), f"{size}: invalid stress score")
    verify(all(row["run_id"] == config["run_id"] for row in (*predictions, *per_example, *stress)),
           f"{size}: row metadata belongs to a different run")
    summary = read(package_dir / "stress_summary.json")
    verify(summary["n_pairs"] == 60 and summary["n_dialogues"] == 20,
           f"{size}: incorrect stress summary counts")
    for field in ("gap", "preference"):
        verify(math.isclose(summary["mean_" + field], mean(row[field] for row in stress)),
               f"{size}: stress summary disagrees with {field} scores")
    print(f"{size}: source hashes, update {best['step']}, 300 updates, 819 predictions, seven metrics, 60 stress pairs")


if __name__ == "__main__":
    manifest = read(PACKAGE / "split_manifest.json")
    partitions = [manifest["splits"][name] for name in ("train", "dev", "stress")]
    verify([len(part) for part in partitions] == [159, 20, 20], "Incorrect split sizes")
    verify(len({example_id for part in partitions for example_id in part}) == 199,
           "Splits overlap or have duplicate IDs")
    verify(len(set(manifest["test_ids"])) == len(manifest["test_ids"]) == 819,
           "Incorrect test IDs")
    for size in ("small", "base"):
        verify_size(size, manifest)
    print("Both model exports passed. Checkpoint weights are outside this archive check.")
