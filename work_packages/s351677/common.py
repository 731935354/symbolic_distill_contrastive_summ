"""Paths, output formats and provenance shared by training and metric workers."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import tempfile

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parent.parent
QUALITY_KEYS = ("alignscore", "unieval_coherence", "unieval_fluency",
                "unieval_relevance", "rouge1", "rouge2", "rougeL")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_provenance():
    source_files = sorted((*PACKAGE.glob("*.py"), *PACKAGE.glob("requirements*.txt"),
                           PACKAGE / "config.json", PACKAGE / "assets.lock.json"))
    git_head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)
    return {
        "data_repository_commit": git_head.stdout.strip() if git_head.returncode == 0 else None,
        "package_source_sha256": {path.name: sha256(path) for path in source_files},
    }


def software():
    names = ("torch", "transformers", "tokenizers", "numpy", "sentencepiece", "safetensors",
             "huggingface-hub", "rouge-score", "spacy", "pytorch-lightning", "nltk")
    installed = {}
    for name in names:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": installed}


def ordered_rows(rows, ids):
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows) or len(set(ids)) != len(ids) or set(by_id) != set(ids):
        raise ValueError("Result IDs do not match the requested examples")
    return [by_id[example_id] for example_id in ids]
