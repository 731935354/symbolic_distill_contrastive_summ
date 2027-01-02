"""Standard Hugging Face T5 backbone, human-reference MLE and isolated evaluation."""
from __future__ import annotations

import gc
import json
import os
import platform
import random
import time
from pathlib import Path

from common import (PACKAGE, MODELS, settings, metadata, run_dir, read_json, read_jsonl,
                    write_json, write_jsonl, fingerprint, provenance, software, sha256,
                    append_event, exact_id_join)
import data


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(int(os.environ.get('RAWR_CPU_THREADS', '4')))


def device_for(requested='auto'):
    import torch
    if requested == 'auto':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Restore the GPU or explicitly request CPU execution.')
    return requested


def synchronize(device):
    import torch
    if device.startswith('cuda'):
        torch.cuda.synchronize(device)


def hardware(device):
    import torch
    return {'device': device, 'gpu': torch.cuda.get_device_name(device) if device.startswith('cuda') else None,
            'cpu': platform.processor(), 'host': platform.node(), 'precision': 'float32',
            'threads': torch.get_num_threads(), 'cuda_runtime': torch.version.cuda,
            'software': software()}


def load_model(size, device, checkpoint=None):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    source = Path(checkpoint) if checkpoint else PACKAGE / 'assets' / size
    if not source.exists():
        raise RuntimeError(f'Model missing at {source}; run setup_assets.py --assets {size}')
    tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(source), local_files_only=True,
                                                torch_dtype=torch.float32).to(device)
    return model, tokenizer


def new_config(size, seed, pilot):
    config = settings()
    if seed != config['seed']:
        raise ValueError('This package implements the agreed mandatory seed 42 only')
    lock = read_json(PACKAGE / 'assets.lock.json')
    asset = lock['models'][size]
    input_file = PACKAGE / 'assets' / size / asset['weight_file']
    if sha256(input_file) != asset['weight_sha256']:
        raise ValueError('Initial model weights do not match assets.lock.json')
    experiment = {**config, 'model_asset': asset,
                  'split_manifest_sha256': sha256(PACKAGE / 'split_manifest.json'), 'pilot': pilot}
    if pilot:
        experiment['training'] = {**config['training'], 'steps': 2, 'eval_every': 2}
        experiment['pilot_counts'] = {'train': 8, 'dev': 2, 'stress': 2}
    return {**metadata(size, seed, pilot), 'experiment': experiment,
            'experiment_fingerprint': fingerprint(experiment),
            'data_hashes': read_json(PACKAGE / 'split_manifest.json')['source_files'],
            'model_revision': asset['revision'], 'tokenizer_revision': asset['revision'],
            'provenance': provenance(), 'status': 'initialized', 'selected_checkpoint': None,
            'selected_update': None, 'actual_seed_count': 1,
            'deviations': ['Low-data 159/20/20 adaptation, fixed 300-update budget and single seed.',
                           'Manual PyTorch MLE loop around standard T5; avoids released trainer test leakage.']}


def initialize_run(size, seed, pilot, device, resume=False):
    directory = run_dir(size, seed, pilot)
    directory.mkdir(parents=True, exist_ok=True)
    candidate = new_config(size, seed, pilot)
    path = directory / 'config.json'
    if path.exists():
        config = read_json(path)
        if config['experiment_fingerprint'] != candidate['experiment_fingerprint']:
            raise ValueError('Existing run uses a different experiment; refusing to overwrite it')
        if not resume:
            raise ValueError('Run already exists. Use --resume to continue the identical configuration.')
        if config.get('training_hardware') and config['training_hardware'] != hardware(device):
            raise ValueError('Resuming on different hardware/software would invalidate resource accounting')
    else:
        config = candidate
        config['training_hardware'] = hardware(device)
        write_json(path, config)
    return directory, config


def encode_human_rows(rows, tokenizer, config):
    encoded = []
    for row in data.mle_view(rows):
        source = tokenizer(config['source_prefix'] + row['dialogue'], truncation=True,
                           max_length=config['max_source_tokens'], return_tensors='pt')
        target = tokenizer(text_target=row['target'], truncation=True,
                           max_length=config['max_target_tokens'], return_tensors='pt')
        labels = target.input_ids.masked_fill(target.attention_mask.eq(0), -100)
        encoded.append({'id': row['id'], 'input_ids': source.input_ids,
                        'attention_mask': source.attention_mask, 'labels': labels})
    return encoded


def generate_rows(model, tokenizer, rows, device, run_id):
    import torch
    cfg = settings()
    model.eval()
    result = []
    with torch.inference_mode():
        for row in rows:
            text = cfg['source_prefix'] + row['dialogue']
            full_length = len(tokenizer(text, truncation=False).input_ids)
            inputs = tokenizer(text, truncation=True, max_length=cfg['max_source_tokens'],
                               return_tensors='pt').to(device)
            generated = model.generate(**inputs, **cfg['generation'])
            tokens = generated[0, 1:].tolist()  # T5 decoder-start is not a generated target token.
            result.append({'run_id': run_id, 'id': row['id'],
                           'prediction': tokenizer.decode(tokens, skip_special_tokens=True).strip(),
                           'generated_tokens': sum(t != tokenizer.pad_token_id for t in tokens),
                           'source_tokens_before_truncation': full_length,
                           'source_truncated': full_length > cfg['max_source_tokens']})
    return result


def optimizer_for(model, cfg):
    import torch
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        (no_decay if name.endswith('bias') or 'layer_norm' in name.lower() or
         'layernorm' in name.lower() else decay).append(parameter)
    return torch.optim.AdamW([{'params': decay, 'weight_decay': cfg['weight_decay']},
                              {'params': no_decay, 'weight_decay': 0.0}],
                             lr=cfg['learning_rate'], betas=tuple(cfg['betas']), eps=cfg['epsilon'])


def backward_mle(model, chosen, device):
    """Accumulate the exact mean over all valid target tokens in eight dialogues."""
    import torch
    token_count = sum(int(row['labels'].ne(-100).sum()) for row in chosen)
    if token_count == 0:
        raise ValueError('MLE batch has no valid targets')
    loss_value = 0.0
    for row in chosen:
        inputs = {key: value.to(device) for key, value in row.items() if key != 'id'}
        count = int(inputs['labels'].ne(-100).sum())
        loss = model(**inputs, use_cache=False).loss * (count / token_count)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite MLE loss')
        loss.backward()
        loss_value += float(loss.detach())
    return loss_value, token_count


def train(size, seed=42, requested_device='auto', pilot=False, resume=False):
    import numpy as np
    import torch
    from transformers import get_linear_schedule_with_warmup
    from evaluation import metric_worker
    seed_all(seed)
    device = device_for(requested_device)
    if device == 'cpu' and requested_device == 'auto' and not pilot:
        raise RuntimeError('Full CPU training requires explicit --device cpu after reviewing the pilot runtime; GPU is unavailable.')
    directory, config = initialize_run(size, seed, pilot, device, resume)
    if config['status'] == 'trained':
        return config
    cfg = config['experiment']
    tr = cfg['training']
    train_rows, dev_rows = data.load('train'), data.load('dev')
    if pilot:
        train_rows, dev_rows = train_rows[:8], dev_rows[:2]
    latest = directory / 'resume.json'
    resume_record = read_json(latest) if latest.exists() else None
    checkpoint = directory / resume_record['checkpoint'] if resume_record else None
    model, tokenizer = load_model(size, device, checkpoint)
    encoded = encode_human_rows(train_rows, tokenizer, cfg)
    optimizer = optimizer_for(model, tr)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, tr['steps'])
    sampler = np.random.default_rng(seed)
    order, cursor, step = sampler.permutation(len(encoded)).tolist(), 0, 0
    elapsed, dev_seconds = 0.0, 0.0
    dev_history = read_json(directory / 'dev_history.json') if (directory / 'dev_history.json').exists() else []
    if resume_record:
        state = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        sampler.bit_generator.state = state['sampler_state']
        order, cursor, step = state['order'], state['cursor'], state['step']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        if device.startswith('cuda'):
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        elapsed, dev_seconds = state['elapsed_seconds'], sum(r['seconds'] for r in dev_history)
        elapsed += sum(r['seconds'] for r in dev_history if r['step'] == step)
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    peak_memory = state.get('training_peak_gpu_bytes', 0) if resume_record else 0

    def evaluate(current_step, path):
        nonlocal dev_seconds
        existing = next((r for r in dev_history if r['step'] == current_step), None)
        if existing:
            return existing
        start = time.perf_counter()
        generated = generate_rows(model, tokenizer, dev_rows, device, config['run_id'])
        write_jsonl(path / 'dev_predictions.jsonl', generated)
        # Release backbone allocations while the independent metric process uses the GPU.
        model.to('cpu')
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
        payload = [{'id': row['id'], 'dialogue': row['dialogue'], 'reference': row['reference_summary'],
                    'prediction': pred['prediction']} for row, pred in zip(dev_rows, generated)]
        scores = metric_worker('alignscore', payload, output=path / 'dev_alignscore.json', device=device)
        model.to(device)
        value = sum(r['alignscore'] for r in scores['scores']) / len(dev_rows)
        seconds = time.perf_counter() - start
        item = {'step': current_step, 'alignscore': value, 'n_dev': len(dev_rows),
                'checkpoint': str(path.relative_to(directory)), 'seconds': seconds,
                'metric_provenance': scores['provenance']}
        dev_history.append(item)
        dev_history.sort(key=lambda r: r['step'])
        dev_seconds += seconds
        write_json(directory / 'dev_history.json', dev_history)
        best = min(dev_history, key=lambda r: (-r['alignscore'], r['step']))
        config.update(selected_checkpoint=best['checkpoint'], selected_update=best['step'],
                      selected_dev_alignscore=best['alignscore'])
        write_json(directory / 'config.json', config)
        print(f'dev step={current_step} AlignScore={value:.6f}; selected={best["step"]}', flush=True)
        return item

    started = time.perf_counter()
    if resume_record and step % tr['eval_every'] == 0:
        evaluate(step, checkpoint)
    for update in range(step + 1, tr['steps'] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        chosen = []
        for _ in range(tr['effective_batch_dialogues']):
            if cursor == len(order):
                order, cursor = sampler.permutation(len(encoded)).tolist(), 0
            chosen.append(encoded[order[cursor]])
            cursor += 1
        loss_value, token_count = backward_mle(model, chosen, device)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tr['gradient_clip_norm'])
        if not torch.isfinite(norm):
            raise RuntimeError('Non-finite gradient norm')
        optimizer.step()
        scheduler.step()
        synchronize(device)
        if device.startswith('cuda'):
            peak_memory = max(peak_memory, torch.cuda.max_memory_allocated(device))
        append_event(directory / 'training_log.jsonl', {'step': update, 'ce_loss': loss_value,
                     'learning_rate': scheduler.get_last_lr()[0], 'valid_tokens': token_count,
                     'dialogue_ids': [r['id'] for r in chosen], 'target_source': 'human'})
        if update == 1 or update % 10 == 0 or pilot:
            print(f'{size} update {update}/{tr["steps"]}: CE={loss_value:.5f}', flush=True)
        if update % tr['eval_every'] == 0:
            target = directory / 'checkpoints' / f'step-{update:04d}'
            target.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(target, safe_serialization=True)
            tokenizer.save_pretrained(target)
            state = {'step': update, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                     'sampler_state': sampler.bit_generator.state, 'order': order, 'cursor': cursor,
                     'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                     'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state_all() if device.startswith('cuda') else [],
                     'elapsed_seconds': elapsed + time.perf_counter() - started,
                     'training_peak_gpu_bytes': peak_memory}
            torch.save(state, target / 'trainer_state.pt')
            write_json(latest, {'checkpoint': str(target.relative_to(directory)), 'step': update})
            evaluate(update, target)
    synchronize(device)
    elapsed += time.perf_counter() - started
    selected = directory / config['selected_checkpoint']
    weights = list(selected.glob('*.safetensors')) + list(selected.glob('pytorch_model*.bin'))
    parameter_count = sum(p.numel() for p in model.parameters())
    resources = {'training_wall_seconds': elapsed, 'development_seconds': dev_seconds,
                 'training_peak_gpu_bytes': peak_memory if device.startswith('cuda') else None,
                 'training_peak_gpu_reason': None if device.startswith('cuda') else 'CPU execution',
                 'training_hardware': hardware(device), 'total_parameters': parameter_count,
                 'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                 'model_weight_bytes': sum(p.stat().st_size for p in weights),
                 'optimizer_updates': tr['steps'], 'resumed': resume,
                 'timing_note': 'Active command intervals; interrupted work before the last saved state may be excluded.'
                                if resume else 'Includes development evaluation and checkpoint I/O; excludes loading/downloads.'}
    write_json(directory / 'training_resources.json', resources)
    config.update(status='trained', checkpoint_weights_sha256={p.name: sha256(p) for p in weights})
    write_json(directory / 'config.json', config)
    del model, optimizer
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return config


def trained_model(size, seed, device, pilot=False):
    directory = run_dir(size, seed, pilot)
    config = read_json(directory / 'config.json')
    if config['status'] != 'trained':
        raise RuntimeError('Training and development-only selection must finish before final prediction/stress scoring')
    if fingerprint(config['experiment']) != config['experiment_fingerprint']:
        raise ValueError('Run configuration was modified after training')
    if new_config(size, seed, pilot)['experiment_fingerprint'] != config['experiment_fingerprint']:
        raise ValueError('Current settings/assets differ from the frozen training configuration')
    checkpoint = directory / config['selected_checkpoint']
    for name, expected in config['checkpoint_weights_sha256'].items():
        if sha256(checkpoint / name) != expected:
            raise ValueError('Selected checkpoint weights changed')
    model, tokenizer = load_model(size, device, checkpoint)
    model.eval()
    return directory, config, model, tokenizer


def predict(size, seed=42, requested_device='auto', pilot=False):
    import torch
    seed_all(seed)
    device = device_for(requested_device)
    directory, config, model, tokenizer = trained_model(size, seed, device, pilot)
    rows = data.load('dev')[:2] if pilot else data.load('test')
    output = directory / 'predictions.jsonl'
    if output.exists() and (directory / 'generation_resources.json').exists():
        exact_id_join(read_jsonl(output), rows)
        resource_record = read_json(directory / 'generation_resources.json')
        if resource_record.get('predictions_sha256') != sha256(output):
            raise ValueError('Prediction file does not match the measured generation interval')
        return read_jsonl(output)
    generate_rows(model, tokenizer, data.load('dev')[:4], device, config['run_id'])
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    start = time.perf_counter()
    predictions = []
    for index, row in enumerate(rows, 1):
        predictions.extend(generate_rows(model, tokenizer, [row], device, config['run_id']))
        if index % 20 == 0:
            print(f'{size}: generated {index}/{len(rows)}', flush=True)
    synchronize(device)
    seconds = time.perf_counter() - start
    write_jsonl(output, predictions)
    write_json(directory / 'generation_resources.json', {
        'predictions_sha256': sha256(output),
        'generation_wall_seconds': seconds, 'seconds_per_example': seconds / len(rows),
        'generated_tokens_per_second': sum(r['generated_tokens'] for r in predictions) / seconds,
        'generation_peak_gpu_bytes': torch.cuda.max_memory_allocated(device) if device.startswith('cuda') else None,
        'generation_peak_gpu_reason': None if device.startswith('cuda') else 'CPU execution',
        'generation_hardware': hardware(device), 'inference_batch_size': 1, 'warmup_examples': 4,
        'n_generated': len(rows), 'generation_settings': settings()['generation']})
    return predictions


def stress(size, seed=42, requested_device='auto', pilot=False):
    from evaluation import score_candidates, preference, edit_ratio, edit_bin
    seed_all(seed)
    device = device_for(requested_device)
    directory, config, model, tokenizer = trained_model(size, seed, device, pilot)
    dialogues = data.load('dev')[:2] if pilot else data.load('stress')
    output = directory / 'stress_scores.jsonl'
    if output.exists():
        existing = read_jsonl(output)
        expected = {(p['dialogue_id'], p['pair_index']) for p in data.contrast_pairs(dialogues)}
        if {(p['dialogue_id'], p['pair_index']) for p in existing} != expected or len(existing) != len(expected):
            raise ValueError('Existing stress scores have incorrect pair IDs')
        return existing
    scores = []
    for pair in data.contrast_pairs(dialogues):
        (positive, p_tokens), (negative, n_tokens) = score_candidates(
            model, tokenizer, pair['dialogue'], [pair['positive'], pair['negative']], device)
        gap = positive - negative
        ratio = edit_ratio(pair['positive'], pair['negative'])
        scores.append({'run_id': config['run_id'], 'dialogue_id': pair['dialogue_id'],
                       'pair_index': pair['pair_index'], 'positive_score': positive,
                       'negative_score': negative, 'gap': gap, 'preference': preference(gap),
                       'edit_ratio': ratio, 'edit_bin': edit_bin(ratio),
                       'positive_words': len(pair['positive'].split()),
                       'negative_words': len(pair['negative'].split()),
                       'positive_tokens': p_tokens, 'negative_tokens': n_tokens})
    write_jsonl(output, scores)
    return scores
