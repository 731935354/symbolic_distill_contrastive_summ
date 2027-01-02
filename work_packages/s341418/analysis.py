"""E1 source-length analysis and E2 dialogue-cluster uncertainty for MLE."""
from __future__ import annotations
import csv
import io
from collections import defaultdict
from common import (PACKAGE, run_dir, read_json, read_jsonl, write_json, atomic_text,
                    exact_id_join, settings, QUALITY_KEYS, provenance, now)
import data


def average(values):
    return sum(values) / len(values) if values else None


def csv_file(path, rows, fields):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def grouped_dialogues(rows):
    groups = defaultdict(list)
    identities = set()
    for row in rows:
        identity = row['dialogue_id'], row['pair_index']
        if identity in identities:
            raise ValueError('Duplicate stress pair')
        identities.add(identity)
        groups[row['dialogue_id']].append(row)
    if not groups or any({r['pair_index'] for r in group} != {0, 1, 2} for group in groups.values()):
        raise ValueError('Each stress dialogue must have exactly the three specified pairs')
    return groups


def bootstrap(rows, other=None, repetitions=2000, seed=2026):
    """Resample dialogue clusters, and preserve pairing across student sizes."""
    import numpy as np
    groups = grouped_dialogues(rows)
    ids = sorted(groups)
    values = np.array([[average([r[k] for r in groups[i]]) for k in ('gap', 'preference')] for i in ids])
    if other is not None:
        second = grouped_dialogues(other)
        if set(second) != set(groups):
            raise ValueError('Paired comparison requires identical dialogue IDs')
        values -= np.array([[average([r[k] for r in second[i]]) for k in ('gap', 'preference')] for i in ids])
    indices = np.random.default_rng(seed).integers(0, len(ids), size=(repetitions, len(ids)))
    samples = values[indices].mean(axis=1)
    return {key: {'mean': float(values[:, j].mean()),
                  'ci95': [float(v) for v in np.percentile(samples[:, j], [2.5, 97.5])]}
            for j, key in enumerate(('gap', 'preference'))}


def summarize_stress(rows):
    groups = grouped_dialogues(rows)
    intervals = bootstrap(rows)
    bins = {}
    for name in ('low', 'medium', 'high'):
        part = [r for r in rows if r['edit_bin'] == name]
        bins[name] = {'count': len(part), 'mean_gap': average([r['gap'] for r in part]),
                      'mean_preference': average([r['preference'] for r in part])}
    return {'n_dialogues': len(groups), 'n_pairs': len(rows), 'overall': intervals,
            'edit_bins': bins, 'bootstrap_unit': 'dialogue', 'bootstrap_seed': 2026,
            'bootstrap_repetitions': 2000, 'tie_tolerance': 1e-8,
            'interpretation': 'Agreement with teacher contrast labels; not verified factual accuracy.'}


def source_group(tokens):
    return '<=256' if tokens <= 256 else '257-512' if tokens <= 512 else '>512'


def analyze(seed=42):
    target = PACKAGE / 'analysis'
    target.mkdir(exist_ok=True)
    test = data.load('test')
    stress_inputs = {(p['dialogue_id'], p['pair_index']): p for p in data.contrast_pairs(data.load('stress'))}
    e1, e2, length_rows, difficulty_rows, all_stress, examples = [], [], [], [], {}, []
    for size in ('small', 'base'):
        directory = run_dir(size, seed)
        metrics = read_json(directory / 'metrics.json')
        if metrics['status'] != 'complete' or metrics['n_test'] != 819:
            raise RuntimeError(f'{size}: complete all three quality evaluators before final analysis')
        predictions = exact_id_join(read_jsonl(directory / 'predictions.jsonl'), test)
        scores = exact_id_join(read_jsonl(directory / 'per_example_scores.jsonl'), test)
        stress_rows = read_jsonl(directory / 'stress_scores.jsonl')
        if len(stress_rows) != 60 or set((r['dialogue_id'], r['pair_index']) for r in stress_rows) != set(stress_inputs):
            raise ValueError('Final analysis requires all 60 held-out pairs')
        all_stress[size] = stress_rows
        summary = summarize_stress(stress_rows)
        write_json(directory / 'stress_summary.json', summary)
        resources = metrics['resources']
        e1.append({'model_size': size, **metrics['quality'],
                   **{key: resources.get(key) for key in ('total_parameters', 'trainable_parameters',
                      'model_weight_bytes', 'training_wall_seconds', 'development_seconds',
                      'training_peak_gpu_bytes', 'generation_wall_seconds', 'seconds_per_example',
                      'generation_peak_gpu_bytes', 'generated_tokens_per_second')}})
        e2.append({'model_size': size, 'n_dialogues': 20, 'n_pairs': 60,
                   'mean_gap': summary['overall']['gap']['mean'],
                   'gap_ci_low': summary['overall']['gap']['ci95'][0],
                   'gap_ci_high': summary['overall']['gap']['ci95'][1],
                   'mean_preference': summary['overall']['preference']['mean'],
                   'preference_ci_low': summary['overall']['preference']['ci95'][0],
                   'preference_ci_high': summary['overall']['preference']['ci95'][1]})
        for group in ('<=256', '257-512', '>512'):
            selected = [score for pred, score in zip(predictions, scores)
                        if source_group(pred['source_tokens_before_truncation']) == group]
            length_rows.append({'model_size': size, 'source_group': group, 'count': len(selected),
                                'alignscore': average([r['alignscore'] for r in selected]),
                                'rougeL': average([r['rougeL'] for r in selected])})
        for dimension, groups in [('edit_bin', ('low', 'medium', 'high')),
                                   ('length_difference', ('negative_shorter', 'same_length', 'negative_longer'))]:
            for group in groups:
                def membership(row):
                    if dimension == 'edit_bin':
                        return row['edit_bin']
                    difference = row['negative_words'] - row['positive_words']
                    return 'negative_shorter' if difference < 0 else 'negative_longer' if difference > 0 else 'same_length'
                selected = [r for r in stress_rows if membership(r) == group]
                difficulty_rows.append({'model_size': size, 'dimension': dimension, 'group': group,
                                        'count': len(selected), 'mean_gap': average([r['gap'] for r in selected]),
                                        'mean_preference': average([r['preference'] for r in selected])})
        for row in sorted(stress_rows, key=lambda r: (r['gap'], r['dialogue_id'], r['pair_index']))[:3]:
            source = stress_inputs[row['dialogue_id'], row['pair_index']]
            display_dialogue = '\n'.join(line.rstrip() for line in source['dialogue'].splitlines())
            examples.append(f"## {size}: {row['dialogue_id']} / pair {row['pair_index']}\n\n"
                            f"Gap: {row['gap']:.6f}; intended-label preference: {row['preference']}.\n\n"
                            f"### Dialogue\n\n{display_dialogue}\n\n"
                            f"### Intended positive\n\n{source['positive']}\n\n"
                            f"### Intended negative\n\n{source['negative']}\n\n"
                            "### Source-based interpretation\n\nSee [the separate source review](examples_review.md) "
                            "for the factual comparison and explicitly qualified hypotheses. "
                            "This generated file contains source excerpts only; it is not review evidence.\n")
    paired = bootstrap(all_stress['base'], other=all_stress['small'])
    write_json(target / 'analysis_provenance.json', {'created': now(), 'code': provenance(),
               'seed': seed, 'inputs': [str(run_dir(size, seed).relative_to(PACKAGE))
                                      for size in ('small', 'base')]})
    write_json(target / 'paired_size_difference.json', paired)
    for size in ('small', 'base'):
        path = run_dir(size, seed) / 'stress_summary.json'
        summary = read_json(path)
        summary['base_minus_small'] = paired
        write_json(path, summary)
    for filename, rows in [('e1_results.csv', e1), ('e2_results.csv', e2),
                            ('source_length.csv', length_rows), ('mle_difficulty.csv', difficulty_rows)]:
        csv_file(target / filename, rows, list(rows[0]))
    # Keep student-reviewed interpretation in a separate file so regenerating tables never destroys it.
    atomic_text(target / 'examples_to_review.md', '# Lowest-gap MLE pairs\n\n'
                'Line-end spaces are removed for display only; experiment inputs are unchanged.\n\n'
                + '\n'.join(examples))
    make_figure(target, e1, e2)
    write_report(e1, e2)
    return {'e1': e1, 'e2': e2, 'base_minus_small': paired}


def make_figure(target, e1, e2):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), constrained_layout=True)
    names = [r['model_size'] for r in e1]
    axes[0].bar(names, [r['alignscore'] for r in e1], color=['#4682b4', '#e3a23b'])
    axes[0].set(title='E1: generated-summary consistency', ylabel='Mean AlignScore', ylim=(0, 1))
    values = [r['mean_preference'] for r in e2]
    axes[1].bar(names, values, color=['#4682b4', '#e3a23b'])
    axes[1].errorbar(names, values, yerr=[[v-r['preference_ci_low'] for v, r in zip(values, e2)],
                                       [r['preference_ci_high']-v for v, r in zip(values, e2)]],
                    fmt='none', color='black', capsize=4)
    axes[1].set(title='E2: intended-label agreement', ylabel='Mean preference (95% cluster CI)', ylim=(0, 1))
    fig.savefig(target / 'mle_size_comparison.pdf')
    fig.savefig(target / 'mle_size_comparison.png', dpi=180)
    plt.close(fig)


def write_report(e1, e2):
    small, base = e1
    ps, pb = e2
    text = r'''% Generated from real run exports; inspect analysis/examples_to_review.md before final submission.
\paragraph{MLE size and factual-error study.}
We adapted FLAN-T5-small and FLAN-T5-base using human-reference cross-entropy
only. The shared checksum-verified protocol removed one exact overlap with the
test set and allocated 159 dialogues to training, 20 to development and 20 to
held-out contrast evaluation. We used 300 AdamW updates, an effective batch of
eight dialogues and seed 42. The checkpoint with the highest development
AlignScore was selected before final test and contrast evaluation.

For E1, we generated summaries for all 819 test dialogues with four beams and
measured consistency, coherence, fluency, relevance, reference overlap and
resource use. Small/base mean AlignScore was SMALLALIGN/BASEALIGN and ROUGE-L
was SMALLROUGE/BASEROUGE. The accompanying source-length table separates
inputs of at most 256, 257--512 and more than 512 tokens; the last group is
subject to source truncation.

For E2, we compared full-target, valid-token-normalized conditional
log-likelihoods for all 60 intended positive/negative pairs. Small/base
agreement with the intended labels was SMALLPREF/BASEPREF. We grouped errors
by lexical edit distance and signed summary-length difference and calculated
95\% intervals by resampling dialogues, retaining each dialogue's three pairs.
These exploratory results describe one seed and a small adaptation set;
they do not establish training stability or verified factual accuracy.
Automatic evaluation and the teacher-provided contrast labels may be noisy.
'''
    for token, value in {'SMALLALIGN': small['alignscore'], 'BASEALIGN': base['alignscore'],
                         'SMALLROUGE': small['rougeL'], 'BASEROUGE': base['rougeL'],
                         'SMALLPREF': ps['mean_preference'], 'BASEPREF': pb['mean_preference']}.items():
        text = text.replace(token, f'{value:.3f}')
    atomic_text(PACKAGE / 'report.generated.tex', text)
