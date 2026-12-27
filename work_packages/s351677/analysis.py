"""Verify and summarize the two real SeqDistill runs."""

import csv
import io
import math
from statistics import mean

from common import QUALITY_KEYS, atomic_text, read_json, read_jsonl, sha256, write_json

SIZES = ("small", "base")
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 2026


def mean_if(rows, key):
    return mean(row[key] for row in rows) if rows else None


def group_stats(rows):
    return {"count": len(rows), "mean_gap": mean_if(rows, "gap"),
            "mean_preference": mean_if(rows, "preference")}


def csv_output(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def verify_run(directory, manifest):
    config = read_json(directory / "config.json")
    dev = read_json(directory / "dev_history.json")
    logs = read_jsonl(directory / "training_log.jsonl")
    if [row["step"] for row in logs] != list(range(1, 301)) or any(
        not math.isfinite(row["loss"]) or row["gradient_norm"] <= 0 for row in logs
    ):
        raise ValueError(f"{directory.name}: expected 300 valid optimizer updates")
    if sum(read_json(directory / "target_sampling.json").values()) != 2400:
        raise ValueError(f"{directory.name}: expected 2,400 target draws")
    if [row["step"] for row in dev] != list(range(50, 301, 50)) or any(
        [score["id"] for score in row["scores"]] != manifest["splits"]["dev"]
        or not math.isclose(mean(score["alignscore"] for score in row["scores"]), row["alignscore"])
        for row in dev
    ):
        raise ValueError(f"{directory.name}: development checkpoint history is incomplete")
    best = min(dev, key=lambda row: (-row["alignscore"], row["step"]))
    if (config["selected_update"], config["selected_checkpoint"]) != (best["step"], best["checkpoint"]):
        raise ValueError(f"{directory.name}: selected checkpoint disagrees with development scores")
    weights = directory / config["selected_checkpoint"] / "model.safetensors"
    if sha256(weights) != config["checkpoint_sha256"]:
        raise ValueError(f"{directory.name}: selected checkpoint hash changed")

    metrics = read_json(directory / "metrics.json")
    predictions = read_jsonl(directory / "predictions.jsonl")
    scores = read_jsonl(directory / "per_example_scores.jsonl")
    if metrics["status"] != "complete" or metrics["n_test"] != 819 or any(
        [row["id"] for row in records] != manifest["test_ids"] for records in (predictions, scores)
    ):
        raise ValueError(f"{directory.name}: expected all 819 test predictions and scores in ID order")
    for key in QUALITY_KEYS:
        if not all(isinstance(row[key], (float, int)) and 0 <= row[key] <= 1 for row in scores):
            raise ValueError(f"{directory.name}: invalid {key} value")
        if not math.isclose(mean(row[key] for row in scores), metrics["quality"][key]):
            raise ValueError(f"{directory.name}: aggregate {key} disagrees with per-example scores")

    stress = read_jsonl(directory / "stress_scores.jsonl")
    expected = [(dialogue, pair) for dialogue in manifest["splits"]["stress"] for pair in range(3)]
    if [(row["dialogue_id"], row["pair_index"]) for row in stress] != expected:
        raise ValueError(f"{directory.name}: did not score precisely the 60 stress pairs")
    if any(not math.isclose(row["positive_score"] - row["negative_score"], row["gap"], abs_tol=1e-10)
           or row["preference"] != (1.0 if row["gap"] > 1e-8 else 0.0 if row["gap"] < -1e-8 else 0.5)
           or min(row["positive_tokens"], row["negative_tokens"]) < 1 for row in stress):
        raise ValueError(f"{directory.name}: invalid stress score")
    if any(row["run_id"] != config["run_id"] for row in [*predictions, *scores, *stress]):
        raise ValueError(f"{directory.name}: inconsistent run IDs")
    return config, metrics, scores, stress


def interval(values):
    import numpy as np

    return np.percentile(values, [2.5, 97.5], axis=0).T.tolist()


def cluster_statistics(stress_by_size, ids):
    import numpy as np

    columns = ("gap", "preference")
    sampled_ids = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(ids), size=(BOOTSTRAP_REPS, len(ids)),
    )
    cluster_means, samples, summaries = {}, {}, {}
    for size, rows in stress_by_size.items():
        by_id = {dialogue: [] for dialogue in ids}
        for row in rows:
            by_id[row["dialogue_id"]].append(row)
        if any(len(group) != 3 for group in by_id.values()):
            raise ValueError("Bootstrap requires three pairs per dialogue")
        cluster_means[size] = np.array([
            [mean(row[column] for row in by_id[dialogue]) for column in columns] for dialogue in ids
        ])
        samples[size] = cluster_means[size][sampled_ids].mean(axis=1)
        bounds = interval(samples[size])
        summaries[size] = {
            "n_dialogues": len(ids), "n_pairs": len(rows),
            **group_stats(rows), "gap_ci_95": bounds[0], "preference_ci_95": bounds[1],
            "bootstrap_repetitions": BOOTSTRAP_REPS, "bootstrap_seed": BOOTSTRAP_SEED,
            "tie_tolerance": 1e-8,
            "edit_bins": {name: group_stats([row for row in rows if row["edit_bin"] == name])
                          for name in ("low", "medium", "high")},
        }
    bounds = interval(samples["base"] - samples["small"])
    delta = (cluster_means["base"] - cluster_means["small"]).mean(axis=0)
    paired = {"mean_gap_difference": float(delta[0]), "mean_preference_difference": float(delta[1]),
              "gap_ci_95": bounds[0], "preference_ci_95": bounds[1]}
    for summary in summaries.values():
        summary["base_minus_small"] = paired
    return summaries


def plot_lengths(path, score_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, panels = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.1, 2.8))
    for size, panel in zip(SIZES, panels):
        rows = score_rows[size]
        bins = range(0, 5 + max(
            max(row["prediction_words"], row["reference_words"])
            for values in score_rows.values() for row in values
        ), 5)
        for key, label in (("prediction_words", "Generated"), ("reference_words", "Human reference")):
            panel.hist([row[key] for row in rows], bins=bins, histtype="step", linewidth=1.6, label=label)
        panel.set(title=f"FLAN-T5-{size}", xlabel="Words per summary")
    panels[0].set_ylabel("Summaries")
    panels[1].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def examples_packet(stress_by_size, stress_rows):
    dialogue_by_id = {row["id"]: row for row in stress_rows}
    text = ["# Lowest likelihood gaps", "",
            "Read each source and assess the intended labels, length, and wording before writing the interpretation.", ""]
    for size, rows in stress_by_size.items():
        text.extend((f"## {size}", ""))
        for row in sorted(rows, key=lambda r: (r["gap"], r["dialogue_id"], r["pair_index"]))[:3]:
            source = dialogue_by_id[row["dialogue_id"]]
            positive, negative = source["pairs"][row["pair_index"]]
            text.extend((
                f"### {row['dialogue_id']} · pair {row['pair_index']}", "",
                f"Gap {row['gap']:.6f} nats/token. Intended-positive preference {row['preference']}.", "",
                "**Dialogue**", "", *[f"> {line}" for line in source["dialogue"].splitlines()], "",
                f"**Teacher positive** — {positive}", "", f"**Teacher negative** — {negative}", "",
            ))
    return "\n".join(text)


def analyze(directories, output, manifest, stress_rows):
    output.mkdir(parents=True, exist_ok=True)
    summaries, lengths, difficulty, e1, e2 = {}, [], [], [], []
    quality_rows, pair_rows = {}, {}
    for size, directory in directories.items():
        config, metrics, rows, pairs = verify_run(directory, manifest)
        quality_rows[size], pair_rows[size] = rows, pairs
        summaries[size] = read_json(directory / "target_sampling.json")
        ratios = [row["prediction_words"] / row["reference_words"] for row in rows if row["reference_words"]]
        lengths.append({
            "model": size, "count": len(rows), "mean_prediction_words": mean_if(rows, "prediction_words"),
            "mean_reference_words": mean_if(rows, "reference_words"),
            "mean_length_ratio": mean(ratios) if ratios else None,
            **{metric: metrics["quality"][metric] for metric in ("rouge1", "rouge2", "rougeL")},
        })
        resources = metrics["resources"]
        e1.append({"model": size, "selected_update": config["selected_update"],
                   **metrics["quality"],
                   **{key: resources[key] for key in (
                       "trainable_parameters", "total_parameters", "model_weight_bytes",
                       "training_wall_seconds", "training_peak_gpu_bytes", "generation_wall_seconds",
                       "generation_peak_gpu_bytes", "seconds_per_example", "generated_tokens_per_second",
                   )}})
        length_bins = {
            "negative_shorter": lambda row: row["negative_words"] < row["positive_words"],
            "equal": lambda row: row["negative_words"] == row["positive_words"],
            "negative_longer": lambda row: row["negative_words"] > row["positive_words"],
        }
        for label in ("low", "medium", "high"):
            group = [row for row in pairs if row["edit_bin"] == label]
            difficulty.append({"model": size, "grouping": "edit_ratio", "group": label, **group_stats(group)})
        for label, belongs in length_bins.items():
            group = [row for row in pairs if belongs(row)]
            difficulty.append({"model": size, "grouping": "word_length", "group": label, **group_stats(group)})

    stress_summary = cluster_statistics(pair_rows, manifest["splits"]["stress"])
    for size, summary in stress_summary.items():
        write_json(directories[size] / "stress_summary.json", summary)
        e2.append({
            "model": size, "n_pairs": summary["n_pairs"], "n_dialogues": summary["n_dialogues"],
            "mean_gap": summary["mean_gap"], "mean_preference": summary["mean_preference"],
            "gap_ci_low": summary["gap_ci_95"][0], "gap_ci_high": summary["gap_ci_95"][1],
            "preference_ci_low": summary["preference_ci_95"][0],
            "preference_ci_high": summary["preference_ci_95"][1],
        })

    write_json(output / "target_sampling.json", summaries)
    write_json(output / "paired_size_difference.json", stress_summary["small"]["base_minus_small"])
    csv_output(output / "output_length.csv", lengths)
    csv_output(output / "seqdistill_difficulty.csv", difficulty)
    csv_output(output / "e1_results.csv", e1)
    csv_output(output / "e2_results.csv", e2)
    plot_lengths(output / "output_lengths.png", quality_rows)
    atomic_text(output / "examples_for_review.md", examples_packet(pair_rows, stress_rows))
