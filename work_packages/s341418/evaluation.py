"""Independent MLE evaluation, including full-target conditional likelihood."""
from __future__ import annotations
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from common import (PACKAGE, QUALITY_KEYS, read_json, read_jsonl, write_json, write_jsonl,
                    metadata, exact_id_join, settings, sha256, software)


def preference(gap, tolerance=1e-8):
    return 1.0 if gap > tolerance else 0.0 if gap < -tolerance else 0.5


def edit_ratio(positive, negative):
    a, b = positive.split(), negative.split()
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1] / max(len(a), len(b), 1)


def edit_bin(ratio):
    return 'low' if ratio <= .15 else 'medium' if ratio <= .30 else 'high'


def normalized_log_likelihood(logits, labels):
    import torch
    mask = labels.ne(-100)
    counts = mask.sum(dim=-1)
    if bool(counts.eq(0).any()):
        raise ValueError('A summary must contain at least EOS')
    safe = labels.masked_fill(~mask, 0)
    values = torch.log_softmax(logits.float(), dim=-1).gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return (values * mask).sum(dim=-1) / counts


def score_candidates(model, tokenizer, dialogue, candidates, device):
    import torch
    config = settings()
    source = tokenizer(config['source_prefix'] + dialogue, max_length=config['max_source_tokens'],
                       truncation=True, return_tensors='pt').to(device)
    result = []
    with torch.inference_mode():
        for candidate in candidates:
            encoded = tokenizer(text_target=candidate, truncation=False, return_tensors='pt')
            labels = encoded.input_ids.to(device)
            labels = labels.masked_fill(encoded.attention_mask.to(device).eq(0), -100)
            output = model(**source, labels=labels, use_cache=False)
            score = float(normalized_log_likelihood(output.logits, labels)[0])
            if not math.isfinite(score):
                raise ValueError('Non-finite conditional likelihood')
            result.append((score, int(labels.ne(-100).sum())))
    return result


def metric_worker(metric, rows, output=None, device='cpu'):
    """Use a separate process/environment so metric dependencies do not affect training."""
    if metric not in ('alignscore', 'unieval', 'rouge'):
        raise ValueError(metric)
    interpreter = os.environ.get(f'RAWR_{metric.upper()}_PYTHON', sys.executable)
    with tempfile.TemporaryDirectory(prefix='rawr-metric-') as temporary:
        source = Path(temporary) / 'input.jsonl'
        destination = Path(temporary) / 'output.json'
        write_jsonl(source, rows)
        command = [interpreter, str(PACKAGE / 'metric_worker.py'), '--metric', metric,
                   '--input', str(source), '--output', str(destination), '--device', device]
        subprocess.run(command, check=True)
        if not destination.exists():
            raise RuntimeError(f'{metric} exited without a result (not a successful score)')
        result = read_json(destination)
        exact_id_join(result['scores'], rows)
        if output:
            write_json(output, result)
        return result


def score_run(directory, metric, source_rows, device):
    directory = Path(directory)
    config = read_json(directory / 'config.json')
    predictions = exact_id_join(read_jsonl(directory / 'predictions.jsonl'), source_rows)
    prediction_hash = sha256(directory / 'predictions.jsonl')
    artifact = directory / f'metric_{metric}.json'
    if artifact.exists():
        existing = read_json(artifact)
        if existing.get('predictions_sha256') != prediction_hash:
            raise ValueError('Predictions changed since this metric was computed')
        merge_scores(directory, source_rows)
        return existing
    rows = [{'id': row['id'], 'dialogue': row['dialogue'],
             'reference': row['reference_summary'], 'prediction': pred['prediction']}
            for row, pred in zip(source_rows, predictions)]
    result = metric_worker(metric, rows, device=device)
    result['predictions_sha256'] = prediction_hash
    result['run_id'] = config['run_id']
    write_json(artifact, result)
    merge_scores(directory, source_rows)
    return result


def merge_scores(directory, source_rows):
    directory = Path(directory)
    config = read_json(directory / 'config.json')
    predictions = exact_id_join(read_jsonl(directory / 'predictions.jsonl'), source_rows)
    records = [{'run_id': config['run_id'], 'id': source['id'],
                **{key: None for key in QUALITY_KEYS},
                'prediction_words': len(pred['prediction'].split()),
                'reference_words': len(source['reference_summary'].split())}
               for source, pred in zip(source_rows, predictions)]
    versions = {}
    for metric in ('alignscore', 'unieval', 'rouge'):
        path = directory / f'metric_{metric}.json'
        if path.exists():
            result = read_json(path)
            if result['predictions_sha256'] != sha256(directory / 'predictions.jsonl'):
                raise ValueError('Metric provenance does not match predictions')
            for row, extra in zip(records, exact_id_join(result['scores'], source_rows)):
                row.update({key: value for key, value in extra.items() if key != 'id'})
            versions[metric] = result['provenance']
    write_jsonl(directory / 'per_example_scores.jsonl', records)
    quality = {key: sum(r[key] for r in records) / len(records)
               if records and all(r[key] is not None for r in records) else None for key in QUALITY_KEYS}
    resources = {}
    for name in ('training_resources.json', 'generation_resources.json'):
        if (directory / name).exists():
            resources.update(read_json(directory / name))
    result = {key: config[key] for key in ('schema_version', 'protocol', 'student_id', 'method',
                                         'model', 'seed', 'run_id', 'pilot')}
    result.update({'status': 'complete' if all(v is not None for v in quality.values()) else 'incomplete',
                   'n_test': len(records) if not config['pilot'] else 0,
                   'n_dev_pilot': len(records) if config['pilot'] else 0,
                   'quality': quality, 'resources': resources, 'metric_versions': versions,
                   'units': {'quality': '0-1', 'time': 'seconds', 'memory': 'bytes'},
                   'limitations': ['Low-data adaptation; one seed; automatic metrics are imperfect.',
                                   'Completion here describes E1 scoring only; check --stage complete also checks E2 and reports.']})
    write_json(directory / 'metrics.json', result)
    config['evaluator_versions'] = versions
    write_json(directory / 'config.json', config)
    return result
