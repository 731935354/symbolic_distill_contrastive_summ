"""Recomputes the frozen averages from the saved per-example files. Needs only Python.

Usage, from the repository root: python work_packages/frozen/check_frozen.py
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def norm(text):
    return text.replace("\r\n", "\n").strip()


def key(row):
    return hashlib.sha256(("rawr-2026-v2\n" + norm(row["dialogue"])).encode()).hexdigest()


def table(name):
    return list(csv.DictReader(open(HERE / "analysis" / name)))


def close(a, b):
    return abs(float(a) - float(b)) < 1e-9


test = read(DATA / "samsum.test.json")
test_texts = {norm(r["text"]) for r in test}
rows = sorted([r for r in read(DATA / "samsum_contrast_200.jsonl") if norm(r["dialogue"]) not in test_texts], key=key)
stress_ids = [key(r) for r in rows[179:]]
assert (len(stress_ids), len(test)) == (20, 819)

for size in ("small", "base"):
    run = HERE / "runs" / f"flan-t5-{size}" / "seed-42"
    e1 = next(r for r in table("frozen_efficiency.csv") if r["model_size"] == size)
    e2 = next(r for r in table("frozen_stress.csv") if r["model_size"] == size)
    quality = json.load(open(run / "metrics.json"))["quality"]
    scores, predictions = read(run / "per_example_scores.jsonl"), read(run / "predictions.jsonl")
    assert [r["id"] for r in test] == [r["id"] for r in scores] == [r["id"] for r in predictions]
    for name, value in quality.items():
        assert close(mean(r[name] for r in scores), value) and close(value, e1[name])

    pairs = read(run / "stress_scores.jsonl")
    assert [(p["dialogue_id"], p["pair_index"]) for p in pairs] == [(d, i) for d in stress_ids for i in range(3)]
    assert all(close(p["gap"], p["positive_score"] - p["negative_score"]) for p in pairs)
    assert close(mean(p["gap"] for p in pairs), e2["mean_gap"])
    assert close(mean(p["preference"] for p in pairs), e2["mean_preference"])
    margins = [m for m in table("frozen_margins.csv") if m["model_size"] == size]
    for i, m in enumerate(margins):
        group = pairs[3 * i:3 * i + 3]
        gap = min(p["positive_score"] for p in group) - max(p["negative_score"] for p in group)
        assert m["dialogue_id"] == group[0]["dialogue_id"] and close(gap, m["set_gap"])
    assert len(margins) == 20 and sum(m["set_ordered"] == "True" for m in margins) == int(e2["dialogues_set_ordered"])
    print(f"{size}: 819 summaries, 60 stress pairs, 20 margins and all averages verified")
