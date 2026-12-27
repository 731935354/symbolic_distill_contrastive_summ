"""SeqDistill training, checkpoint reload and conditional likelihood scoring."""

import random

import numpy as np
import torch

from data import TARGET_NAMES


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def training_batches(rows, batch_size, seed):
    """Shuffle each pass through the dialogues, using a separate RNG for targets."""
    source_rng = np.random.default_rng(seed)
    target_rng = random.Random(seed)
    order = iter(())
    while True:
        batch = []
        for _ in range(batch_size):
            index = next(order, None)
            if index is None:
                order = iter(source_rng.permutation(len(rows)))
                index = next(order)
            row = rows[index]
            target_index = target_rng.randrange(len(TARGET_NAMES))
            batch.append((row["dialogue"], row["targets"][target_index], TARGET_NAMES[target_index]))
        yield batch


def encode_source(tokenizer, sources, config):
    return tokenizer(
        [config["prefix"] + source for source in sources],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=config["max_source_tokens"],
    )


def encode_targets(tokenizer, targets, max_tokens=None):
    options = {} if max_tokens is None else {"truncation": True, "max_length": max_tokens}
    encoded = tokenizer(text_target=targets, padding=True, return_tensors="pt", **options)
    return encoded["input_ids"].masked_fill(encoded["attention_mask"] == 0, -100)


def make_optimizer(model, config):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            group = no_decay if name.endswith(".bias") or "layer_norm" in name else decay
            group.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config["learning_rate"], betas=(0.9, 0.999), eps=1e-8,
    )


def train_update(model, tokenizer, optimizer, batch, config, device):
    """Accumulate one-dialogue microbatches weighted by valid token count."""
    sources, targets, _ = zip(*batch)
    inputs = encode_source(tokenizer, sources, config)
    labels = encode_targets(tokenizer, list(targets), config["max_training_target_tokens"])
    valid_tokens = (labels != -100).sum(dim=1).tolist()
    total_tokens = sum(valid_tokens)
    if not all(valid_tokens):
        raise ValueError("Every training target must contain at least one token")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    mean_loss = 0.0
    for index, count in enumerate(valid_tokens):
        item = {key: value[index:index + 1].to(device) for key, value in inputs.items()}
        loss = model(**item, labels=labels[index:index + 1].to(device)).loss
        weighted_loss = loss * (count / total_tokens)
        if not torch.isfinite(weighted_loss).item():
            raise RuntimeError("Training loss is not finite")
        weighted_loss.backward()
        mean_loss += weighted_loss.detach().item()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), config["max_grad_norm"], error_if_nonfinite=True,
    ).item()
    if grad_norm <= 0:
        raise RuntimeError("Training produced zero gradients")
    optimizer.step()
    return {"loss": mean_loss, "gradient_norm": grad_norm, "valid_target_tokens": total_tokens}


@torch.inference_mode()
def generate(model, tokenizer, dialogue, config, device):
    return generate_details(model, tokenizer, dialogue, config, device)["prediction"]


@torch.inference_mode()
def generate_details(model, tokenizer, dialogue, config, device):
    source_tokens = len(tokenizer(config["prefix"] + dialogue, truncation=False,
                                  verbose=False)["input_ids"])
    inputs = encode_source(tokenizer, [dialogue], config).to(device)
    ids = model.generate(**inputs, **config["generation"])
    tokens = ids[0, 1:]
    return {
        "prediction": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        "generated_tokens": int(tokens.ne(tokenizer.pad_token_id).sum().item()),
        "source_tokens_before_truncation": source_tokens,
        "source_truncated": source_tokens > config["max_source_tokens"],
    }


@torch.inference_mode()
def score_pair(model, tokenizer, dialogue, pair, config, device):
    inputs = encode_source(tokenizer, [dialogue, dialogue], config).to(device)
    labels = encode_targets(tokenizer, list(pair)).to(device)
    valid = labels.ne(-100)
    counts = valid.sum(dim=1)
    if not counts.all().item():
        raise ValueError("Every scored summary must contain at least one token")
    logits = model(**inputs, labels=labels).logits.float()
    selected = logits.log_softmax(dim=-1).gather(
        -1, labels.masked_fill(~valid, 0).unsqueeze(-1),
    ).squeeze(-1)
    positive, negative = (
        selected.masked_fill(~valid, 0).sum(dim=1) / counts
    ).tolist()
    gap = positive - negative
    return {
        "positive_score": positive,
        "negative_score": negative,
        "positive_tokens": int(counts[0].item()),
        "negative_tokens": int(counts[1].item()),
        "gap": gap,
        "preference": 1.0 if gap > 1e-8 else 0.0 if gap < -1e-8 else 0.5,
    }
