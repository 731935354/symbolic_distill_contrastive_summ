"""Acceptance checks. Missing experiments fail explicitly rather than passing on fixtures."""
from __future__ import annotations
import math
from common import (PACKAGE, run_dir, read_json, read_jsonl, exact_id_join, QUALITY_KEYS,
                    sha256, settings)
import data


def check_data():
    manifest, splits, _ = data.build()
    if read_json(PACKAGE / 'split_manifest.json') != manifest:
        raise ValueError('Manifest mismatch')
    sets = [set(manifest['splits'][name]) for name in ('train', 'dev', 'stress')]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError('Overlapping splits')
    view = data.mle_view(splits['train'])
    if any(r['target_source'] != 'human' or 'summaries' in r for r in view):
        raise ValueError('Teacher targets leaked into MLE')
    return {'counts': manifest['counts'], 'excluded': manifest['excluded'], 'human_targets': len(view)}


def check_complete():
    check_data()
    expected_test = data.load('test')
    expected_pairs = {(p['dialogue_id'], p['pair_index']) for p in data.contrast_pairs(data.load('stress'))}
    failures = []
    for size in ('small', 'base'):
        directory = run_dir(size)
        try:
            config = read_json(directory / 'config.json')
            if config['pilot'] or config['status'] != 'trained':
                raise ValueError('No completed final training run')
            history = read_json(directory / 'dev_history.json')
            if [r['step'] for r in history] != [50, 100, 150, 200, 250, 300]:
                raise ValueError('Missing development checkpoint evaluations')
            best = min(history, key=lambda r: (-r['alignscore'], r['step']))
            if config['selected_update'] != best['step']:
                raise ValueError('Checkpoint is not the earliest development-score winner')
            checkpoint = directory / config['selected_checkpoint']
            for name, digest in config['checkpoint_weights_sha256'].items():
                if sha256(checkpoint / name) != digest:
                    raise ValueError('Checkpoint hash mismatch')
            predictions = read_jsonl(directory / 'predictions.jsonl')
            exact_id_join(predictions, expected_test)
            if [r['id'] for r in predictions] != [r['id'] for r in expected_test]:
                raise ValueError('Predictions must preserve test-file order')
            if config['data_hashes'] != data.HASHES:
                raise ValueError('Run input hashes differ from the agreed sources')
            train_ids = set(read_json(PACKAGE / 'split_manifest.json')['splits']['train'])
            training_log = read_jsonl(directory / 'training_log.jsonl')
            if set(r['step'] for r in training_log) != set(range(1, 301)):
                raise ValueError('Missing optimizer update evidence')
            if any(r['target_source'] != 'human' or len(r['dialogue_ids']) != 8 or
                   not set(r['dialogue_ids']) <= train_ids for r in training_log):
                raise ValueError('Training log violates human-only training split/batch')
            scores = exact_id_join(read_jsonl(directory / 'per_example_scores.jsonl'), expected_test)
            for row in scores:
                if any(not isinstance(row.get(k), (int, float)) or not math.isfinite(row[k])
                       or not 0 <= row[k] <= 1 for k in QUALITY_KEYS):
                    raise ValueError('Invalid or missing quality scores')
            stress = read_jsonl(directory / 'stress_scores.jsonl')
            if len(stress) != 60 or {(r['dialogue_id'], r['pair_index']) for r in stress} != expected_pairs:
                raise ValueError('Missing/duplicated stress pair IDs')
            from evaluation import preference
            for row in stress:
                if abs(row['gap'] - (row['positive_score'] - row['negative_score'])) > 1e-10:
                    raise ValueError('Gap calculation mismatch')
                if row['preference'] != preference(row['gap']):
                    raise ValueError('Preference calculation mismatch')
            summary = read_json(directory / 'stress_summary.json')
            if (summary['n_dialogues'], summary['n_pairs']) != (20, 60):
                raise ValueError('Invalid stress summary counts')
            metrics = read_json(directory / 'metrics.json')
            if metrics['status'] != 'complete' or metrics['n_test'] != 819:
                raise ValueError('Incomplete E1 metrics')
            resources = metrics['resources']
            if resources['predictions_sha256'] != sha256(directory / 'predictions.jsonl'):
                raise ValueError('Generation resource provenance differs from predictions')
            if resources['n_generated'] != 819 or resources['optimizer_updates'] != 300:
                raise ValueError('Resource measurement counts differ from the final run')
            for key in ('training_wall_seconds', 'development_seconds', 'generation_wall_seconds',
                        'seconds_per_example', 'generated_tokens_per_second', 'total_parameters',
                        'trainable_parameters', 'model_weight_bytes'):
                if not math.isfinite(resources[key]) or resources[key] <= 0:
                    raise ValueError(f'Invalid resource measurement: {key}')
            for key in QUALITY_KEYS:
                if abs(metrics['quality'][key] - sum(r[key] for r in scores) / 819) > 1e-10:
                    raise ValueError(f'Aggregate quality differs from per-example values: {key}')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append(f'{size}: {exc}')
    for name in ('analysis/source_length.csv', 'analysis/mle_difficulty.csv', 'analysis/e1_results.csv',
                 'analysis/e2_results.csv', 'analysis/mle_size_comparison.pdf', 'analysis/examples_review.md',
                 'report.tex', 'contribution.md'):
        path = PACKAGE / name
        if not path.exists():
            failures.append(f'Missing {name}')
        elif path.suffix in ('.md', '.tex') and ('PENDING' in path.read_text() or 'NOT RUN' in path.read_text()):
            failures.append(f'Unfinished evidence in {name}')
    if failures:
        raise RuntimeError('Package is incomplete:\n- ' + '\n- '.join(failures))
    return {'status': 'complete', 'models': 2, 'predictions_per_model': 819, 'stress_pairs_per_model': 60}
