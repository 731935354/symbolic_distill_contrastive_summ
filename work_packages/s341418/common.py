"""Shared I/O and experiment provenance for the independent MLE package."""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

PACKAGE = Path(__file__).resolve().parent
REPOSITORY = PACKAGE.parents[1]
QUALITY_KEYS = ('alignscore', 'unieval_coherence', 'unieval_fluency',
                'unieval_relevance', 'rouge1', 'rouge2', 'rougeL')
MODELS = {'small': 'google/flan-t5-small', 'base': 'google/flan-t5-base'}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f'{path}:{number}: empty JSONL row')
            rows.append(json.loads(line))
    return rows


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_jsonl(path, rows):
    atomic_text(path, ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def settings():
    return read_json(PACKAGE / 'config.json')


def run_dir(size, seed=42, pilot=False):
    if size not in MODELS:
        raise ValueError(f'Unsupported size: {size}')
    return PACKAGE / ('pilot' if pilot else 'runs') / f'flan-t5-{size}' / f'seed-{seed}'


def metadata(size, seed=42, pilot=False):
    return {'schema_version': 'rawr-results-v1', 'protocol': 'rawr-fast-2026-12-06',
            'student_id': 's341418', 'method': 'mle', 'model': MODELS[size], 'seed': seed,
            'run_id': f's341418__mle__flan-t5-{size}__seed{seed}' + ('__pilot' if pilot else ''),
            'pilot': pilot}


def software():
    names = ['torch', 'transformers', 'tokenizers', 'numpy', 'sentencepiece',
             'safetensors', 'huggingface-hub', 'rouge-score', 'spacy', 'pytorch-lightning']
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': versions}


def provenance():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPOSITORY, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {'git_commit': commit, 'package_source_sha256': {
        p.name: sha256(p) for p in sorted(PACKAGE.glob('*.py'))}}


@contextlib.contextmanager
def command_lock():
    """Prevent two processes from mutating this owner's experiment artifacts."""
    import fcntl
    with (PACKAGE / '.command.lockfile').open('w') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another s341418 command is running; inspect its log before retrying.') from exc
        stream.write(str(os.getpid()))
        stream.flush()
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def append_event(filename, value):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'time': now(), **value}, ensure_ascii=False, allow_nan=False) + '\n')


def exact_id_join(rows, expected, key='id'):
    ids = [row[key] for row in rows]
    expected_ids = [row[key] for row in expected]
    if len(set(ids)) != len(ids) or set(ids) != set(expected_ids) or len(ids) != len(expected_ids):
        raise ValueError(f'ID mismatch: {len(ids)} rows for {len(expected_ids)} expected unique IDs')
    index = {row[key]: row for row in rows}
    return [index[item] for item in expected_ids]
