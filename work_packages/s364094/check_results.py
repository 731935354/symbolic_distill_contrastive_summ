"""Recomputes every reported average from the saved per-example files. Needs only Python.

Usage, from the repository root: python work_packages/s364094/check_results.py
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
KEYS = ["alignscore", "unieval_coherence", "unieval_fluency", "unieval_relevance", "rouge1", "rouge2", "rougeL"]


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def norm(text):
    return text.replace("\r\n", "\n").strip()


def key(row):
    return hashlib.sha256(("rawr-2026-v2\n" + norm(row["dialogue"])).encode()).hexdigest()


def close(a, b):
    return abs(float(a) - float(b)) < 1e-9


test = read(DATA / "samsum.test.json")
test_texts = {norm(r["text"]) for r in test}
rows = sorted([r for r in read(DATA / "samsum_contrast_200.jsonl") if norm(r["dialogue"]) not in test_texts], key=key)
stress_ids = [key(r) for r in rows[179:]]
assert (len(rows), len(stress_ids), len(test)) == (199, 20, 819)

table = {name: {r["model_size"]: r for r in csv.DictReader(open(HERE / "analysis" / f"{name}.csv"))}
         for name in ("e1_results", "e2_results")}
margins = list(csv.DictReader(open(HERE / "analysis" / "margins.csv")))

for size in ("small", "base"):
    run = HERE / "runs" / f"flan-t5-{size}" / "seed-42"
    metrics = json.load(open(run / "metrics.json"))
    scores, predictions = read(run / "per_example_scores.jsonl"), read(run / "predictions.jsonl")
    assert [r["id"] for r in test] == [r["id"] for r in scores] == [r["id"] for r in predictions]
    for k in KEYS:
        value = mean(r[k] for r in scores)
        assert close(value, metrics["quality"][k]) and close(value, table["e1_results"][size][k])

    log = read(run / "training_log.jsonl")
    assert [r["step"] for r in log] == list(range(1, 301))
    dev, config = json.load(open(run / "dev_history.json")), json.load(open(run / "config.json"))
    assert [d["step"] for d in dev] == [50, 100, 150, 200, 250, 300]
    assert max(dev, key=lambda d: d["alignscore"])["step"] == config["selected_step"]

    pairs = read(run / "stress_scores.jsonl")
    assert [(p["dialogue_id"], p["pair_index"]) for p in pairs] == [(d, i) for d in stress_ids for i in range(3)]
    assert all(close(p["gap"], p["positive_score"] - p["negative_score"]) for p in pairs)
    e2 = table["e2_results"][size]
    assert close(mean(p["gap"] for p in pairs), e2["mean_gap"])
    assert close(mean(p["preference"] for p in pairs), e2["mean_preference"])
    own = [m for m in margins if m["model_size"] == size]
    for i, m in enumerate(own):
        group = pairs[3 * i:3 * i + 3]
        gap = min(p["positive_score"] for p in group) - max(p["negative_score"] for p in group)
        assert m["dialogue_id"] == group[0]["dialogue_id"] and close(gap, m["set_gap"])
    assert len(own) == 20 and sum(m["set_ordered"] == "True" for m in own) == int(e2["dialogues_set_ordered"])
    print(f"{size}: 819 summaries, 60 stress pairs, 20 margins and all averages verified")
