"""Fixed, independently reproducible splits; MLE targets are human references only."""
from __future__ import annotations

import hashlib
from pathlib import Path
from common import PACKAGE, REPOSITORY, read_json, read_jsonl, sha256, write_json

HASHES = {
    'samsum_contrast_200.jsonl': '0d0ed8923cc2cd1066e58292b7d1f8c5b5af1fc68f67d4f127a66c2db5383020',
    'samsum.test.json': '020c2fc43360a2c5d4655cf32e818f2ca48c3511dcd3a0433b74ebae19e2061f',
}
SPLIT_PROTOCOL = 'rawr-2026-v2'


def normalize(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Expected nonempty text')
    return text.replace('\r\n', '\n').strip()


def stable_id(dialogue):
    return hashlib.sha256(('rawr-2026-v2\n' + normalize(dialogue)).encode('utf-8')).hexdigest()


def build(data_root=None):
    root = Path(data_root) if data_root else REPOSITORY / 'data'
    if not root.is_absolute():
        root = REPOSITORY / root
    actual = {name: sha256(root / name) for name in HASHES}
    if actual != HASHES:
        raise ValueError(f'Input checksum mismatch: expected {HASHES}, got {actual}')
    augmented = read_jsonl(root / 'samsum_contrast_200.jsonl')
    test_raw = read_jsonl(root / 'samsum.test.json')
    if len(augmented) != 200 or len(test_raw) != 819:
        raise ValueError('The fixed input counts must be 200 and 819')
    test_sources = {normalize(row['text']): str(row['id']) for row in test_raw}
    if len({str(row['id']) for row in test_raw}) != 819:
        raise ValueError('Duplicate test IDs')
    excluded, retained = [], []
    for index, row in enumerate(augmented, 1):
        dialogue = normalize(row['dialogue'])
        if len(row['summaries']) != 3:
            raise ValueError('Expected exactly three contrast pairs per dialogue')
        normalize(row['reference_summary'])
        for pair in row['summaries']:
            normalize(pair['pos'])
            normalize(pair['neg'])
        if dialogue in test_sources:
            excluded.append({'augmented_row': index, 'test_id': test_sources[dialogue],
                             'dialogue_id': stable_id(dialogue)})
        else:
            retained.append({**row, 'dialogue': dialogue, 'id': stable_id(dialogue)})
    retained.sort(key=lambda row: row['id'])
    if len(retained) != 199 or len({row['id'] for row in retained}) != 199:
        raise ValueError('Expected 199 distinct eligible augmented dialogues')
    if [(r['augmented_row'], r['test_id']) for r in excluded] != [(38, '13809894')]:
        raise ValueError('Unexpected overlap exclusion; review inputs without changing the protocol')
    splits = {'train': retained[:159], 'dev': retained[159:179], 'stress': retained[179:]}
    manifest = {'protocol': SPLIT_PROTOCOL, 'source_files': actual,
                'normalization': 'replace CRLF with LF, then strip outer whitespace; preserve case/internal spacing',
                'splits': {name: [r['id'] for r in rows] for name, rows in splits.items()},
                'test_ids': [str(r['id']) for r in test_raw], 'excluded': excluded,
                'counts': {'train': 159, 'dev': 20, 'stress': 20, 'stress_pairs': 60, 'test': 819}}
    return manifest, splits, test_raw


def prepare(data_root=None):
    manifest, _, _ = build(data_root)
    path = PACKAGE / 'split_manifest.json'
    if path.exists() and read_json(path) != manifest:
        raise ValueError('Existing manifest differs; do not overwrite a different split')
    write_json(path, manifest)
    return manifest


def load(split, data_root=None):
    manifest, splits, test_raw = build(data_root)
    if not (PACKAGE / 'split_manifest.json').exists():
        raise RuntimeError('Run prepare first')
    if read_json(PACKAGE / 'split_manifest.json') != manifest:
        raise ValueError('Saved manifest no longer matches the source files')
    if split == 'test':
        return [{'id': str(r['id']), 'dialogue': normalize(r['text']),
                 'reference_summary': r['summary']} for r in test_raw]
    if split not in splits:
        raise ValueError(f'Unknown split: {split}')
    return splits[split]


def mle_view(rows):
    """Drop all teacher material at the boundary of the training pipeline."""
    return [{'id': row['id'], 'dialogue': row['dialogue'],
             'target': row['reference_summary'], 'target_source': 'human'} for row in rows]


def contrast_pairs(rows):
    for row in rows:
        for index, pair in enumerate(row['summaries']):
            yield {'dialogue_id': row['id'], 'pair_index': index,
                   'dialogue': row['dialogue'], 'positive': pair['pos'], 'negative': pair['neg']}
