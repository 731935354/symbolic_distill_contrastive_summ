"""Command line for MarginContrast (s364094), using the code of the notebook.

Usage, from the repository root:
    python work_packages/s364094/run.py prepare
    python work_packages/s364094/run.py pilot   --model small --out PATH --python EVALUATOR_PYTHON
    python work_packages/s364094/run.py train   --model small --out PATH --python EVALUATOR_PYTHON
    python work_packages/s364094/run.py predict --model small --checkpoint PATH --out PATH
    python work_packages/s364094/run.py stress  --model small --checkpoint PATH --out PATH
    python work_packages/s364094/run.py score   --model small --metric rouge --out PATH --python EVALUATOR_PYTHON
    python work_packages/s364094/run.py analyze --out PATH
    python work_packages/s364094/run.py check --stage data
    python work_packages/s364094/run.py check --stage complete
"""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = HERE / "split_manifest.json"
WORKER = REPO / "work_packages" / "s341418" / "metric_worker.py"   # evaluators, from s341418
QUALITY = ["alignscore", "unieval_coherence", "unieval_fluency", "unieval_relevance", "rouge1", "rouge2", "rougeL"]
MARGIN, ALPHA = 15.0, 1.0
UPDATES, BATCH, LEARNING_RATE, EVAL_EVERY = 300, 8, 3e-5, 50
REVISIONS = {"small": "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab",      # public FLAN-T5 weights
             "base": "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"}


# ---------- 1. Data (notebook section 1) ----------

def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def norm(text):
    return text.replace("\r\n", "\n").strip()


def key(row):
    return hashlib.sha256(("rawr-2026-v2\n" + norm(row["dialogue"])).encode()).hexdigest()


def load_data(root):
    """Returns the four splits and a manifest that lists exactly what is in them."""
    names = ("samsum_contrast_200.jsonl", "samsum.test.json")
    aug, test = [read(root / name) for name in names]
    test_ids = {norm(r["text"]): r["id"] for r in test}

    # drop the dialogue that also appears in the test set, then sort in a fixed order
    overlap = [(i, r) for i, r in enumerate(aug, 1) if norm(r["dialogue"]) in test_ids]
    rows = sorted([r for r in aug if norm(r["dialogue"]) not in test_ids], key=key)
    splits = {"train": rows[:159], "dev": rows[159:179], "stress": rows[179:]}

    counts = {name: len(part) for name, part in splits.items()}
    manifest = {
        "protocol": "rawr-2026-v2",
        "source_files": {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names},
        "normalization": "replace CRLF with LF, then strip outer whitespace; preserve case/internal spacing",
        "splits": {name: [key(r) for r in part] for name, part in splits.items()},
        "test_ids": [r["id"] for r in test],
        "excluded": [{"augmented_row": i, "test_id": test_ids[norm(r["dialogue"])], "dialogue_id": key(r)}
                     for i, r in overlap],
        "counts": {**counts, "stress_pairs": 3 * counts["stress"], "test": len(test)},
    }
    return {**splits, "test": test}, manifest


# ---------- 2. Model (notebook sections 5 and 6) ----------
# torch is imported inside the functions, so that prepare and check run without it.

def load_model(path, revision=None):
    if revision is None and not (Path(path) / "config.json").exists():
        sys.exit(f"No trained model in {path}. Give its folder with --checkpoint.")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(path, **options)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, **options).float().to(device)
    model.eval()
    return tok, model


def encode(tok, model, dialogue):
    return tok("summarize: " + norm(dialogue), truncation=True, max_length=512, return_tensors="pt").to(model.device)


def generate(tok, model, dialogue):
    """Returns the summary and the number of generated tokens (end token included)."""
    import torch
    with torch.no_grad():
        out = model.generate(**encode(tok, model, dialogue), do_sample=False, num_beams=4, max_new_tokens=128,
                             length_penalty=1.0, early_stopping=True)
    n_tokens = int((out[0][1:] != tok.pad_token_id).sum())
    return tok.decode(out[0], skip_special_tokens=True).strip(), n_tokens


# ---------- 3. Test summaries (notebook section 8) ----------

def summarize_test(tok, model, dev, test):
    """Summarizes every test dialogue and measures time and memory."""
    import torch
    cuda = torch.cuda.is_available()
    wait = torch.cuda.synchronize if cuda else (lambda: None)
    for r in dev[:4]:                               # warm-up, not timed
        generate(tok, model, r["dialogue"])
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    rows = []
    for r in test:
        wait()
        start = time.perf_counter()
        text, n_tokens = generate(tok, model, r["text"])
        wait()
        rows.append({"id": r["id"], "prediction": text, "generated_tokens": n_tokens,
                     "seconds": time.perf_counter() - start})
        if len(rows) % 100 == 0:
            print(f"{len(rows)}/{len(test)}", flush=True)

    seconds = sum(r["seconds"] for r in rows)
    info = {"n": len(rows), "seconds": seconds, "seconds_per_summary": seconds / len(rows),
            "tokens_per_second": sum(r["generated_tokens"] for r in rows) / seconds,
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
            "parameters": sum(p.numel() for p in model.parameters()),
            "gpu": torch.cuda.get_device_name(0) if cuda else None}
    return rows, info


# ---------- 4. Stress test (notebook section 10) ----------

def edit_ratio(a, b):
    """Share of words that must change to turn one summary into the other."""
    a, b = a.split(), b.split()
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(len(a), len(b), 1)


def full_score(tok, model, dialogue, summary):
    """Average log-probability per token of the full summary, and its number of tokens."""
    import torch
    labels = tok(summary, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        logp = model(**encode(tok, model, dialogue), labels=labels).logits.float().log_softmax(-1)
    return logp.gather(-1, labels.unsqueeze(-1)).mean().item(), labels.shape[1]


def stress_rows(tok, model, stress):
    """Does the model give each correct summary a higher score than its corrupted version?"""
    rows = []
    for r in stress:
        for i, s in enumerate(r["summaries"]):
            pos, pos_tokens = full_score(tok, model, r["dialogue"], s["pos"])
            neg, neg_tokens = full_score(tok, model, r["dialogue"], s["neg"])
            gap, ratio = pos - neg, edit_ratio(s["pos"], s["neg"])
            rows.append({"dialogue_id": key(r), "pair_index": i, "positive_score": pos, "negative_score": neg,
                         "gap": gap, "preference": 1.0 if gap > 1e-8 else 0.0 if gap < -1e-8 else 0.5,
                         "edit_ratio": ratio,
                         "edit_bin": "low" if ratio <= 0.15 else "medium" if ratio <= 0.30 else "high",
                         "positive_words": len(s["pos"].split()), "negative_words": len(s["neg"].split()),
                         "positive_tokens": pos_tokens, "negative_tokens": neg_tokens})
    return rows


# ---------- 5. Scoring (notebook section 9) ----------

def run_metric(python, metric, device, rows, output):
    """Runs one evaluator in its own Python environment, because it needs older libraries."""
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "input.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        command = [python, WORKER, "--metric", metric, "--input", source, "--output", Path(output).resolve(),
                   "--device", device]
        done = subprocess.run(command, env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"{metric} failed:\n{done.stderr[-2000:]}")
    return json.load(open(output, encoding="utf-8"))["scores"]


# ---------- 6. Analysis (notebook sections 10 and 11) ----------

def interval(values):
    """Mean and 95% interval, resampling the 20 dialogues (not the 60 pairs)."""
    import numpy as np
    values = np.array(values)
    pick = np.random.default_rng(2026).integers(0, len(values), size=(2000, len(values)))
    return {"mean": float(values.mean()),
            "ci95": [float(x) for x in np.percentile(values[pick].mean(axis=1), [2.5, 97.5])]}


def per_dialogue(pairs, field):
    return [mean(x[field] for x in pairs[i:i + 3]) for i in range(0, len(pairs), 3)]


def edit_bins(pairs):
    out = {}
    for name in ("low", "medium", "high"):
        group = [x for x in pairs if x["edit_bin"] == name]
        out[name] = {"count": len(group), "mean_gap": mean(x["gap"] for x in group) if group else None,
                     "mean_preference": mean(x["preference"] for x in group) if group else None}
    return out


def margin_rows(size, pairs):
    """Per dialogue: weakest correct vs strongest corrupted, as in the loss."""
    out = []
    for i in range(0, len(pairs), 3):
        low = min(x["positive_score"] for x in pairs[i:i + 3])
        high = max(x["negative_score"] for x in pairs[i:i + 3])
        out.append({"model_size": size, "dialogue_id": pairs[i]["dialogue_id"], "min_positive_score": low,
                    "max_negative_score": high, "set_gap": low - high, "set_ordered": low > high,
                    "reaches_training_margin": low - high >= MARGIN})
    return out


def worst_pairs(size, pairs, stress):
    """The 3 lowest-gap pairs, to read by hand."""
    by_id, text = {key(r): r for r in stress}, []
    for x in sorted(pairs, key=lambda x: x["gap"])[:3]:
        r = by_id[x["dialogue_id"]]
        s = r["summaries"][x["pair_index"]]
        text.append(f"## {size} | gap {x['gap']:+.3f} | dialogue {x['dialogue_id'][:8]}, pair {x['pair_index']}\n\n"
                    f"DIALOGUE:\n{r['dialogue']}\n\nCORRECT: {s['pos']}\n\nCORRUPTED: {s['neg']}\n\n"
                    f"TEACHER'S ERROR NOTE: {s.get('factual_errors_of_neg')}\n")
    return text


def draw_figures(folder, pairs, logs, best_steps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"small": "#4682b4", "base": "#c8781e"}

    fig, ax = plt.subplots(figsize=(3.5, 2.7), constrained_layout=True)
    for x, size in enumerate(pairs):
        gaps = sorted(p["gap"] for p in pairs[size])
        ax.scatter([x + ((i * 7) % 11 - 5) * 0.025 for i in range(len(gaps))], gaps, s=12, alpha=0.65,
                   color=colors[size], linewidths=0)
        ax.hlines(mean(gaps), x - 0.2, x + 0.2, color="black", linewidth=1.5)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(pairs)), list(pairs))
    ax.set(xlim=(-0.5, 1.5), xlabel="FLAN-T5 size (bar = mean)", ylabel="S(correct) - S(corrupted)")
    for kind in ("pdf", "png"):
        fig.savefig(folder / f"pair_gaps.{kind}", dpi=200)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), constrained_layout=True)
    for size, log in logs.items():
        for ax, field in zip(axes, ("ce_loss", "mean_set_gap")):
            values = [x[field] for x in log]
            smooth = [mean(values[max(0, i - 9):i + 1]) for i in range(len(values))]   # last 10 updates
            best = best_steps[size]
            ax.plot(range(1, len(values) + 1), smooth, color=colors[size], label=size)
            ax.plot(best, smooth[best - 1], "o", color=colors[size])                   # selected checkpoint
    axes[0].set(xlabel="Update", ylabel="CE loss")
    axes[0].legend(frameon=False)
    axes[1].set(xlabel="Update", ylabel="Gap used in the loss")
    axes[1].axhline(0, color="grey", linewidth=0.8, linestyle="--")
    for kind in ("pdf", "png"):
        fig.savefig(folder / f"loss_curves.{kind}", dpi=200)


# ---------- 7. Training (notebook sections 3 and 5) ----------

def candidates(r):
    # 0 = human, 1-3 = correct, 4-6 = corrupted
    return [r["reference_summary"]] + [s["pos"] for s in r["summaries"]] + [s["neg"] for s in r["summaries"]]


def dialogue_loss(tok, model, r, ce_idx):
    """CE summed over target tokens, and the gap: weakest correct - strongest corrupted."""
    from transformers.modeling_outputs import BaseModelOutput
    texts = candidates(r)
    # CE target first, then the 3 other correct ones, then the 3 corrupted ones
    order = [ce_idx] + [i for i in range(4) if i != ce_idx] + [4, 5, 6]
    src = encode(tok, model, r["dialogue"])
    tgt = tok([texts[i] for i in order], padding=True, truncation=True, max_length=128,
              return_tensors="pt").to(model.device)
    labels = tgt.input_ids.masked_fill(tgt.attention_mask == 0, -100)      # ignore padding

    enc = model.get_encoder()(**src).last_hidden_state                     # read the dialogue once
    logits = model(encoder_outputs=BaseModelOutput(last_hidden_state=enc.expand(7, -1, -1)),
                   attention_mask=src.attention_mask.expand(7, -1), labels=labels).logits

    mask = labels != -100
    logp = logits.float().log_softmax(-1).gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
    scores = logp.sum(1) / mask.sum(1)
    return -logp[0].sum(), scores[1:4].min() - scores[4:].max()


def train_model(tok, model, train, dev, dev_score, folder, updates, eval_every, seed):
    """Trains with loss = CE + max(0, 15 - gap) and saves the checkpoint with the best dev AlignScore."""
    import torch
    import transformers
    cuda = torch.cuda.is_available()
    is_no_decay = lambda n: n.endswith("bias") or "layer_norm" in n
    params = list(model.named_parameters())
    opt = torch.optim.AdamW([
        {"params": [p for n, p in params if not is_no_decay(n)], "weight_decay": 0.01},
        {"params": [p for n, p in params if is_no_decay(n)], "weight_decay": 0.0}], lr=LEARNING_RATE)
    sched = transformers.get_linear_schedule_with_warmup(opt, 0, UPDATES)
    pick_dialogue, pick_target = random.Random(seed), random.Random(seed + 1)
    deck, log, dev_log, best, dev_time = [], [], [], -1.0, 0.0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    model.train()
    for step in range(1, updates + 1):
        chosen = []
        for _ in range(BATCH):
            if not deck:
                deck = train[:]
                pick_dialogue.shuffle(deck)
            chosen.append((deck.pop(), pick_target.randrange(4)))
        n_tokens = sum(len(tok(candidates(r)[i], truncation=True, max_length=128).input_ids) for r, i in chosen)

        opt.zero_grad()
        ce_total, gaps = 0.0, []
        for r, i in chosen:
            ce, gap = dialogue_loss(tok, model, r, i)
            loss = ce / n_tokens + ALPHA * torch.clamp(MARGIN - gap, min=0) / BATCH
            loss.backward()
            ce_total += ce.item() / n_tokens
            gaps.append(gap.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        penalty = sum(max(0.0, MARGIN - g) for g in gaps) / BATCH
        log.append({"step": step, "ce_loss": ce_total, "contrast_loss": penalty, "total_loss": ce_total + penalty,
                    "mean_set_gap": sum(gaps) / BATCH, "active_hinge_fraction": sum(g < MARGIN for g in gaps) / BATCH})

        if step % eval_every == 0:
            t = time.time()
            model.eval()
            predictions = [generate(tok, model, r["dialogue"])[0] for r in dev]
            value = dev_score(dev, predictions)
            model.train()
            dev_time += time.time() - t
            dev_log.append({"step": step, "alignscore": value, "n_dev": len(dev), "predictions": predictions})
            if value > best:                        # ties keep the earlier checkpoint
                best, best_step = value, step
                model.save_pretrained(folder)
                tok.save_pretrained(folder)
            last = log[-eval_every:]
            print(f"step {step} | CE {mean(x['ce_loss'] for x in last):.3f} | "
                  f"gap {mean(x['mean_set_gap'] for x in last):+.3f} | dev AlignScore {value:.3f}", flush=True)

    info = {"best_step": best_step, "best_dev": best, "train_seconds": time.time() - start, "dev_seconds": dev_time,
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "transformers": transformers.__version__, "torch": torch.__version__}
    return log, dev_log, info


# ---------- 8. Commands ----------

def run_dir(args, size=None):
    return Path(args.out) / "runs" / f"flan-t5-{size or args.model}" / f"seed-{args.seed}"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def new_file(args, name):
    """Path of a result file. Stops if it exists, so finished results are never overwritten."""
    path = run_dir(args) / name
    if path.exists():
        sys.exit(f"{path} already exists. Choose another folder with --out.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def run_id(args, size):
    return f"s364094__margincontrast__flan-t5-{size}__seed{args.seed}"


def write_rows(path, args, rows, size=None):
    name = {"run_id": run_id(args, size or args.model)}
    path.write_text("".join(json.dumps({**name, **r}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def start_training(args, run, train, dev, updates, eval_every):
    """Loads the public model, trains it and saves the logs. Used by train and pilot."""
    import torch

    def dev_score(dev, predictions):
        """Average AlignScore. An empty summary counts as 0."""
        rows = [{"id": str(i), "dialogue": norm(r["dialogue"]), "prediction": p}
                for i, (r, p) in enumerate(zip(dev, predictions)) if p]
        if not rows:
            return 0.0
        with tempfile.TemporaryDirectory() as folder:
            scores = run_metric(args.python, "alignscore", args.device, rows, Path(folder) / "scores.json")
        return sum(s["alignscore"] for s in scores) / len(dev)

    random.seed(args.seed)
    torch.manual_seed(args.seed)                    # also seeds the GPU
    tok, model = load_model(f"google/flan-t5-{args.model}", REVISIONS[args.model])
    log, dev_log, info = train_model(tok, model, train, dev, dev_score, run / "checkpoint", updates, eval_every,
                                     args.seed)

    write_json(run / "dev_history.json", dev_log)
    write_json(run / "training.json", info)
    write_json(run / "config.json", {
        **json.load(open(HERE / "config.json", encoding="utf-8")), "seed": args.seed,
        "model": f"google/flan-t5-{args.model}", "model_revision": REVISIONS[args.model],
        "run_id": run_id(args, args.model), "selected_step": info["best_step"],
        "selected_dev_alignscore": info["best_dev"],
        "checkpoint": {"file": "model.safetensors", "location": "checkpoint/ in this folder, not in Git",
                       "sha256": hashlib.sha256((run / "checkpoint" / "model.safetensors").read_bytes()).hexdigest()}})
    (run / "training_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log), encoding="utf-8")
    print(f"Selected update {info['best_step']} (dev AlignScore {info['best_dev']:.3f}). Saved to {run}")


def train(args):
    run = new_file(args, "training_log.jsonl").parent
    data, _ = load_data(REPO / "data")
    start_training(args, run, data["train"], data["dev"], UPDATES, EVAL_EVERY)


def pilot(args):
    """A short trial of the whole pipeline on training and dev dialogues. Not used as a result."""
    run = Path(args.out) / "pilot" / f"flan-t5-{args.model}" / f"seed-{args.seed}"
    if (run / "training_log.jsonl").exists():
        sys.exit(f"{run} already has a pilot. Choose another folder with --out.")
    run.mkdir(parents=True, exist_ok=True)
    data, _ = load_data(REPO / "data")
    dev = data["dev"][:2]
    start_training(args, run, data["train"], dev, args.updates, args.updates)

    tok, model = load_model(run / "checkpoint")     # the saved model must give the same summaries again
    again = [generate(tok, model, r["dialogue"])[0] for r in dev]
    same = again == json.load(open(run / "dev_history.json", encoding="utf-8"))[-1]["predictions"]
    write_rows(run / "stress_scores.jsonl", args, stress_rows(tok, model, dev))
    rows = [{"id": str(i), "dialogue": norm(r["dialogue"]), "reference": r["reference_summary"], "prediction": p}
            for i, (r, p) in enumerate(zip(dev, again))]
    for metric in args.metrics:
        scores = run_metric(args.python, metric, args.device, rows, run / f"{metric}.json")
        print(metric, {k: round(mean(s[k] for s in scores), 3) for k in scores[0] if k != "id"})
    print("Same summaries after reloading the checkpoint:", same)


def predict(args):
    path = new_file(args, f"predictions_first_{args.limit}.jsonl" if args.limit else "predictions.jsonl")
    data, _ = load_data(REPO / "data")
    tok, model = load_model(args.checkpoint or run_dir(args) / "checkpoint")
    rows, info = summarize_test(tok, model, data["dev"], data["test"][:args.limit])
    write_rows(path, args, rows)
    if not args.limit:
        write_json(path.parent / "generation.json", info)
    print(f"{info['n']} summaries, {info['seconds_per_summary']:.2f} s each. Saved to {path}")


def stress(args):
    path = new_file(args, "stress_scores.jsonl")
    data, _ = load_data(REPO / "data")
    tok, model = load_model(args.checkpoint or run_dir(args) / "checkpoint")
    rows = stress_rows(tok, model, data["stress"])
    write_rows(path, args, rows)
    print(f"Prefers the correct summary in {sum(r['preference'] == 1 for r in rows)}/{len(rows)} pairs, "
          f"mean gap {sum(r['gap'] for r in rows) / len(rows):.3f}. Saved to {path}")


def score(args):
    path = new_file(args, f"{args.metric}.json")
    test, predictions = load_data(REPO / "data")[0]["test"], read(run_dir(args) / "predictions.jsonl")
    assert [r["id"] for r in test] == [p["id"] for p in predictions], "predictions.jsonl is not complete"
    rows = [{"id": r["id"], "dialogue": norm(r["text"]), "reference": r["summary"], "prediction": p["prediction"]}
            for r, p in zip(test, predictions)]
    scores = run_metric(args.python, args.metric, args.device, rows, path)
    print(", ".join(f"{k} {mean(s[k] for s in scores):.3f}" for k in scores[0] if k != "id"), f"| Saved to {path}")


def analyze(args):
    """Joins the scores of both models and builds the tables and figures."""
    folder = Path(args.out) / "analysis"
    if (folder / "e1_results.csv").exists():
        sys.exit(f"{folder} already has results. Choose another folder with --out.")
    folder.mkdir(parents=True, exist_ok=True)
    data, _ = load_data(REPO / "data")
    e1, e2, margins, worst, pairs, logs, best_steps = [], [], [], [], {}, {}, {}

    for size in ("small", "base"):
        run = run_dir(args, size)
        load = lambda name: json.load(open(run / f"{name}.json", encoding="utf-8"))
        raw = {metric: load(metric) for metric in ("alignscore", "unieval", "rouge")}
        train, gen = load("training"), load("generation")
        pairs[size], logs[size] = read(run / "stress_scores.jsonl"), read(run / "training_log.jsonl")
        best_steps[size] = train["best_step"]

        # E1: one row per test summary, then the averages
        rows = [{"id": r["id"], "prediction_words": len(p["prediction"].split()),
                 "reference_words": len(r["summary"].split())}
                for r, p in zip(data["test"], read(run / "predictions.jsonl"))]
        for metric in ("rouge", "alignscore", "unieval"):
            for row, s in zip(rows, raw[metric]["scores"]):
                assert row["id"] == s["id"]
                row.update(s)
        write_rows(run / "per_example_scores.jsonl", args, rows, size)
        quality = {k: mean(r[k] for r in rows) for k in QUALITY}
        gpu_bytes = lambda gb: None if gb is None else round(gb * 2**30)
        resources = {
            "training_wall_seconds": train["train_seconds"], "development_seconds": train["dev_seconds"],
            "training_peak_gpu_bytes": gpu_bytes(train["peak_gpu_gb"]),
            "total_parameters": gen["parameters"], "trainable_parameters": gen["parameters"],
            "model_weight_bytes": gen["parameters"] * 4, "model_weight_bytes_note": "FP32 parameters x 4 bytes",
            "generation_wall_seconds": gen["seconds"], "seconds_per_example": gen["seconds_per_summary"],
            "generated_tokens_per_second": gen["tokens_per_second"],
            "generation_peak_gpu_bytes": gpu_bytes(gen["peak_gpu_gb"]),
            "hardware": {"gpu": train["gpu"], "precision": "float32", "torch": train["torch"],
                         "transformers": train["transformers"]}}
        write_json(run / "metrics.json", {
            "schema_version": "rawr-results-v1", "protocol": "rawr-fast-2026-12-06", "student_id": "s364094",
            "method": "margincontrast", "model": f"google/flan-t5-{size}", "seed": args.seed,
            "run_id": run_id(args, size), "status": "complete", "n_test": len(rows), "quality": quality,
            "resources": resources, "evaluators": {m: {"provenance": raw[m]["provenance"]} for m in raw}})
        e1.append({"model_size": size, **quality, "prediction_words": mean(r["prediction_words"] for r in rows),
                   "selected_step": train["best_step"],
                   **{k: v for k, v in resources.items() if not isinstance(v, (dict, str))}})

        # E2: stress pairs
        gap, pref = [interval(per_dialogue(pairs[size], k)) for k in ("gap", "preference")]
        own = margin_rows(size, pairs[size])
        margins += own
        worst += worst_pairs(size, pairs[size], data["stress"])
        e2.append({"model_size": size, "n_dialogues": 20, "n_pairs": 60,
                   "mean_gap": gap["mean"], "gap_ci_low": gap["ci95"][0], "gap_ci_high": gap["ci95"][1],
                   "mean_preference": pref["mean"], "preference_ci_low": pref["ci95"][0],
                   "preference_ci_high": pref["ci95"][1], "dialogues_set_ordered": sum(m["set_ordered"] for m in own),
                   "dialogues_reaching_margin": sum(m["reaches_training_margin"] for m in own)})

    difference = {k: interval([b - a for a, b in zip(per_dialogue(pairs["small"], k), per_dialogue(pairs["base"], k))])
                  for k in ("gap", "preference")}
    for size in pairs:
        write_json(run_dir(args, size) / "stress_summary.json", {
            "n_dialogues": 20, "n_pairs": 60,
            "overall": {k: interval(per_dialogue(pairs[size], k)) for k in ("gap", "preference")},
            "edit_bins": edit_bins(pairs[size]), "bootstrap_unit": "dialogue", "bootstrap_seed": 2026,
            "bootstrap_repetitions": 2000, "base_minus_small": difference})

    write_json(folder / "paired_size_difference.json", difference)
    write_csv(folder / "margins.csv", margins)
    (folder / "worst_pairs.md").write_text("\n".join(worst), encoding="utf-8")
    draw_figures(folder, pairs, logs, best_steps)
    write_csv(folder / "e2_results.csv", e2)
    write_csv(folder / "e1_results.csv", e1)
    print(f"Tables and figures saved to {folder}")


def check_data(root):
    """The split built from the data files must equal the one used for the experiments."""
    _, manifest = load_data(root)
    if manifest != json.load(open(MANIFEST, encoding="utf-8")):
        sys.exit("The data or the split differs from split_manifest.json")
    print("Data and split are correct:", manifest["counts"])


def prepare(args):
    root = REPO / args.data_root
    if not MANIFEST.exists():                       # never overwrite an existing split
        MANIFEST.write_text(json.dumps(load_data(root)[1], indent=2) + "\n", encoding="utf-8")
    check_data(root)


def check(args):
    check_data(REPO / "data")
    if args.stage == "complete":
        sys.exit(subprocess.run([sys.executable, HERE / "check_results.py"]).returncode)


def main():
    parser = argparse.ArgumentParser(description="MarginContrast (s364094)")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prepare", help="build the split, or check it if it exists")
    p.add_argument("--data-root", default="data")
    p.set_defaults(run=prepare)

    p = commands.add_parser("pilot", help="short trial of the whole pipeline, without the test and stress sets")
    p.add_argument("--updates", type=int, default=10, help="number of training updates")
    p.add_argument("--metrics", nargs="+", choices=["alignscore", "unieval", "rouge"],
                   default=["alignscore", "unieval", "rouge"])
    p.set_defaults(run=pilot)

    p = commands.add_parser("train", help="train one model: 300 updates, best checkpoint by dev AlignScore")
    p.set_defaults(run=train)

    p = commands.add_parser("predict", help="summarize the 819 test dialogues")
    p.add_argument("--split", choices=["test"], default="test")
    p.add_argument("--limit", type=int, help="only the first N dialogues, saved under another file name")
    p.set_defaults(run=predict)

    p = commands.add_parser("stress", help="score the 60 stress pairs")
    p.set_defaults(run=stress)

    p = commands.add_parser("score", help="score the test summaries with one metric")
    p.add_argument("--metric", choices=["alignscore", "unieval", "rouge"], required=True)
    p.set_defaults(run=score)

    p = commands.add_parser("analyze", help="build the tables and figures for both models")
    p.set_defaults(run=analyze)

    for name in ("pilot", "train", "predict", "stress", "score", "analyze"):
        p = commands.choices[name]
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--out", default=HERE, help="folder that holds runs/ and analysis/")
        if name != "analyze":
            p.add_argument("--model", choices=["small", "base"], required=True)
        if name in ("pilot", "train", "score"):
            p.add_argument("--python", default=sys.executable, help="Python of the evaluator environment")
            p.add_argument("--device", default="cuda:0", help="device of the evaluator: cuda:0 or cpu")
        if name in ("predict", "stress"):
            p.add_argument("--checkpoint", help="folder of the trained model (default: checkpoint/ in the run folder)")

    p = commands.add_parser("check", help="check the data, or the data and all results")
    p.add_argument("--stage", choices=["data", "complete"], required=True)
    p.set_defaults(run=check)

    args = parser.parse_args()
    try:
        args.run(args)
    except FileNotFoundError as error:
        sys.exit(f"Missing file: {error.filename}. Run the earlier commands first.")


if __name__ == "__main__":
    main()
