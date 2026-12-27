from pathlib import Path
"""Official metric adapters, adapted from the team’s s341418 metric_worker.py."""
import argparse
import math
import os
import sys
from common import PACKAGE, read_json, read_jsonl, write_json, sha256, software


def check_source(name, lock):
    import subprocess
    path = PACKAGE / 'external' / name
    actual = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != lock['sources'][name]['revision']:
        raise ValueError(f'{name} source revision changed')
    return path


def alignscore(rows, device, lock):
    source = check_source('AlignScore', lock)
    sys.path.insert(0, str(source / 'src'))
    checkpoint = PACKAGE / 'assets' / 'alignscore' / 'AlignScore-base.ckpt'
    if sha256(checkpoint) != lock['models']['alignscore']['checkpoint_sha256']:
        raise ValueError('AlignScore checkpoint checksum mismatch')
    roberta = PACKAGE / 'assets' / 'roberta'
    # The upstream chooses architecture by substring; the local directory must retain it.
    roberta_named = PACKAGE / 'assets' / 'roberta-base'
    if not roberta_named.exists():
        roberta_named.symlink_to('roberta', target_is_directory=True)
    # Lightning 1.9 checkpoints contain non-tensor hyperparameters. Only load the
    # official checkpoint whose SHA-256 was verified above, in this worker process.
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    from alignscore import AlignScore
    import alignscore.inference as inference
    Original = inference.BERTAlignModel

    class PinnedAlignModel(Original):
        @classmethod
        def load_from_checkpoint(cls, checkpoint_path, **kwargs):
            kwargs['model'] = str(roberta_named)
            return super().load_from_checkpoint(checkpoint_path, **kwargs)

    inference.BERTAlignModel = PinnedAlignModel
    scorer = AlignScore(model=str(roberta_named), batch_size=1, device=device,
                        ckpt_path=str(checkpoint), evaluation_mode='nli_sp', verbose=False)
    scores = scorer.score(contexts=[r['dialogue'] for r in rows], claims=[r['prediction'] for r in rows])
    import spacy
    return [{'id': r['id'], 'alignscore': float(v)} for r, v in zip(rows, scores)], {
        'backbone': 'roberta-base', 'mode': 'nli_sp', 'source': lock['sources']['AlignScore'],
        'checkpoint': lock['models']['alignscore'], 'backbone_asset': lock['models']['roberta'],
        'spacy_model': spacy.load('en_core_web_sm').meta['version'],
        'compatibility': 'Pinned local backbone passed through Lightning checkpoint loader; torch 2.6.0 with Lightning 1.9.5.'}


def unieval(rows, device, lock):
    path = check_source('UniEval', lock)
    sys.path.insert(0, str(path))
    from metric import evaluator as module
    from metric.scorer import UniEvaluator
    from utils import convert_to_json

    class PinnedUniEvaluator(UniEvaluator):
        def __init__(self, model_name_or_path, **kwargs):
            super().__init__(str(PACKAGE / 'assets' / 'unieval'), **kwargs)

        def score(self, inputs, batch_size=1):
            return super().score(inputs, batch_size=1)

    module.UniEvaluator = PinnedUniEvaluator
    evaluator = module.SumEvaluator(device=device)
    payload = convert_to_json(output_list=[r['prediction'] for r in rows],
                              src_list=[r['dialogue'] for r in rows],
                              ref_list=[r['reference'] for r in rows])
    scores = evaluator.evaluate(payload, dims=['coherence', 'fluency', 'relevance'], overall=False)
    return [{'id': row['id'], **{'unieval_' + k: float(v) for k, v in score.items()}}
            for row, score in zip(rows, scores)], {
        'source': lock['sources']['UniEval'], 'model': lock['models']['unieval'],
        'max_input_length': 1024, 'batch_size': 1,
        'dimensions': ['coherence', 'fluency', 'relevance']}


def rouge(rows):
    from rouge_score.rouge_scorer import RougeScorer
    scorer = RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    return [{'id': row['id'], **{key: float(value.fmeasure) for key, value in
             scorer.score(row['reference'], row['prediction']).items()}} for row in rows], {
        'aggregation': 'arithmetic mean of per-example F1', 'use_stemmer': False,
        'scale': '0-1'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metric', required=True, choices=['alignscore', 'unieval', 'rouge'])
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get('RAWR_CPU_THREADS', '4')))
    rows = read_jsonl(args.input)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Evaluator requires nonempty rows with unique IDs')
    if any(not r['prediction'].strip() for r in rows) and args.metric != 'rouge':
        raise ValueError('Empty prediction: official neural evaluator has undefined empty-text behavior; inspect and document it.')
    if args.metric == 'rouge':
        scores, provenance = rouge(rows)
    else:
        lock = read_json(PACKAGE / 'assets.lock.json')
        scores, provenance = globals()[args.metric](rows, args.device, lock)
    if len(scores) != len(rows):
        raise RuntimeError('Evaluator returned missing rows')
    for row in scores:
        for key, value in row.items():
            if key != 'id' and (not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f'Invalid {key} value: {value}')
    provenance['software'] = software()
    write_json(args.output, {'scores': scores, 'provenance': provenance})


if __name__ == '__main__':
    main()
