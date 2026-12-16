"""Stage 1: pretrain a base model to predict the next token of a text corpus.

The text can be any .txt files (data_path) and the tokenizer char, byte or bpe (tokenizer). The training loop here,
train_on_text, is also what continues training a model on new text (finetune.py), and what Trainer runs.
"""
import os
from dataclasses import dataclass, field
from typing import List, Union

import torch

from .checkpoint import load_checkpoint, load_into, mark_finished, save_checkpoint
from .config import to_dict
from .data import encode_text_bytes, expand_paths, get_text_batch, read_text_bytes
from .model import ModelConfig, Transformer
from .tokenizer import train_tokenizer
from .training import (MetricsLogger, TrainConfig, clear_state, load_state, make_optimizer, metrics_path,
                       optimizer_step, resolve_device, save_state, set_seed, setup_precision, skip_if_finished)


@dataclass
class TrainingArguments(TrainConfig):
    """ options for training on plain text: what Trainer takes, and what pretrain and finetune share """
    # the text to train on: a file, a directory of .txt files, a glob pattern like "data/*.txt", or a list of these
    # (python -m charlm prepare-data downloads larger datasets)
    data_path: Union[str, List[str]] = "data/input.txt"
    val_fraction: float = 0.1  # the last part of each file is held out for validation...
    max_val_chars: int = 0  # ...up to this many tokens per file (0 = no limit; a big corpus needs little)
    batch_size: int = 64
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 200  # batches averaged for each loss estimate
    patience: int = 3  # stop after this many evaluations without val loss improvement (0 = never stop early)
    sample_tokens: int = 300  # length of the text sample printed at the end


@dataclass
class PretrainConfig(TrainingArguments):
    out_path: str = "checkpoints/base.pt"
    tokenizer: str = "char"  # char, byte or bpe (see tokenizer.py)
    vocab_size: int = 1024  # how many tokens a bpe tokenizer learns (char and byte tokenizers have a fixed size)
    model: ModelConfig = field(default_factory=ModelConfig)  # its vocab_size is set from the tokenizer


@torch.no_grad()
def estimate_loss(model, splits, cfg, device):
    """ average loss over eval_iters random batches of each split """
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_text_batch(data, cfg.batch_size, model.config.block_size, device)
            losses[k] = model(x, y)[1].item()
        out[name] = losses.mean().item()
    model.train()
    return out


def load_splits(paths, tokenizer, val_fraction, max_val_chars):
    """ {'train', 'val'} token tensors: the end of each file is its validation part """
    train, val = [], []
    for path in paths:
        data = encode_text_bytes(tokenizer, read_text_bytes(path))
        n_val = len(data) - int((1 - val_fraction) * len(data))
        if max_val_chars:
            n_val = min(n_val, max_val_chars)
        train.append(data[:len(data) - n_val])
        val.append(data[len(data) - n_val:])
    join = lambda parts: parts[0] if len(parts) == 1 else torch.cat(parts)
    return {'train': join(train), 'val': join(val)}


def chars_per_token(tokenizer, data, sample=1_000_000):
    """ how many characters a token stands for on average. Data with more than sample tokens is measured on
    100 pieces spread evenly over it, so every file of a corpus counts """
    if len(data) <= sample:
        return len(tokenizer.decode(data.tolist())) / len(data)
    piece = sample // 100
    starts = torch.linspace(0, len(data) - piece, 100).long().tolist()
    return sum(len(tokenizer.decode(data[s:s + piece].tolist())) for s in starts) / (100 * piece)


def pretrain(cfg, on_eval=None):
    """ the pretrain command: builds the tokenizer and the model that cfg describes, trains them on cfg.data_path
    and returns (model, tokenizer). on_eval is as in train_on_text """
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    if skip_if_finished(cfg):
        return load_checkpoint(cfg.out_path, device)[:2]
    tokenizer = train_tokenizer(cfg.tokenizer, files=cfg.data_path, vocab_size=cfg.vocab_size)
    cfg.model.vocab_size = tokenizer.vocab_size
    model = Transformer(cfg.model).to(device)
    train_on_text(cfg, model, tokenizer, device, on_eval)
    return model, tokenizer


def train_on_text(cfg, model, tokenizer, device, on_eval=None):
    """ the training loop for plain text: predict the next token on random windows of cfg.data_path.
    Saves the checkpoint with the lowest val loss to cfg.out_path, leaves the model with those weights and returns
    the checkpoint's metadata. on_eval(row, model, tokenizer) is called at every evaluation with the metrics just
    logged, e.g. to draw them while the model trains (see notebook.py) """
    stage = 'finetune' if model.trained else 'pretrain'
    model.train()
    paths = expand_paths(cfg.data_path)
    splits = load_splits(paths, tokenizer, cfg.val_fraction, cfg.max_val_chars)
    for name, data in splits.items():
        if len(data) <= model.config.block_size:
            raise ValueError(f"the {name} split has {len(data)} tokens, too few for block_size "
                             f"{model.config.block_size}")
    # the loss is per token, and a bpe token is several characters long, so losses of models with different
    # tokenizers can only be compared per character: val_loss_per_char = val_loss / ratio
    ratio = chars_per_token(tokenizer, splits['val'])
    print(f"device {device} | {model.num_params() / 1e6:.2f}M parameters | {tokenizer.kind} tokenizer, "
          f"vocab {tokenizer.vocab_size}")
    print(f"{len(paths)} file(s) | {len(splits['train']):,} train / {len(splits['val']):,} val tokens | "
          f"{ratio:.2f} characters per token")
    fingerprint = [[path, os.path.getsize(path)] for path in paths]  # a resumed run must train on the same data

    optimizer = make_optimizer(model, cfg)
    scaler = setup_precision(cfg, device, model)
    best_val_loss, evals_without_improvement = float('inf'), 0
    start_iter, state = (load_state(cfg.out_path, model, optimizer, device, cfg, scaler) if cfg.resume
                         else (0, None))
    if state is not None:
        if state.get('data', fingerprint) != fingerprint:
            raise ValueError(f"the data files changed since the interrupted run was saved "
                             f"({state['data']} -> {fingerprint}); restore them or delete the .state.pt file")
        best_val_loss, evals_without_improvement = state['best_val_loss'], state['evals_without_improvement']
    logger = MetricsLogger(metrics_path(cfg.out_path), append=state is not None, keep_until=start_iter)

    for it in range(start_iter, cfg.max_iters + 1):  # the last iteration only evaluates the final update
        if (it % cfg.eval_interval == 0 or it == cfg.max_iters) and not (state is not None and it == start_iter):
            losses = estimate_loss(model, splits, cfg, device)
            per_char = losses['val'] / ratio
            row = logger.log(it, train_loss=losses['train'], val_loss=losses['val'], val_loss_per_char=per_char)
            if on_eval is not None:
                on_eval(row, model, tokenizer)
            # keep the model with the lowest val loss, and stop once it stops improving
            if losses['val'] < best_val_loss:
                best_val_loss, evals_without_improvement = losses['val'], 0
                save_checkpoint(cfg.out_path, model, tokenizer,
                                {'stage': stage, 'iter': it, 'val_loss': best_val_loss,
                                 'val_loss_per_char': per_char, 'config': to_dict(cfg)})
            else:
                evals_without_improvement += 1
                if cfg.patience and evals_without_improvement >= cfg.patience:
                    print(f"early stopping: val loss has not improved for {cfg.patience} evaluations")
                    break
            if (it // cfg.eval_interval) % cfg.state_every == 0:
                save_state(cfg.out_path, model, optimizer, it, cfg, scaler, best_val_loss=best_val_loss,
                           evals_without_improvement=evals_without_improvement, data=fingerprint)
        if it == cfg.max_iters:
            break

        x, y = get_text_batch(splits['train'], cfg.batch_size, model.config.block_size, device)
        _, loss = model(x, y)
        optimizer_step(model, optimizer, loss, it, cfg, scaler)

    mark_finished(cfg.out_path)
    clear_state(cfg.out_path)
    meta = load_into(cfg.out_path, model, tokenizer)  # back to the best weights
    print(f"saved best model (val loss {best_val_loss:.4f} per token, {best_val_loss / ratio:.4f} per character) "
          f"to {cfg.out_path}")
    if cfg.sample_tokens:
        context = torch.tensor([tokenizer.encode('\n')], dtype=torch.long, device=device)
        print(tokenizer.decode(model.generate(context, cfg.sample_tokens)[0].tolist()))
    return meta
