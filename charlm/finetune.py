"""Fine-tuning: continue training a trained model on new text.

A base model that already knows the language needs far fewer steps to pick up a new style or topic than a model
trained from scratch, and it ends up better when the new text is small. The model keeps its tokenizer, so
the new text must be made of tokens it knows: any text for a byte or bpe tokenizer, the base model's characters for
a char tokenizer (python -m charlm prepare-data files ... cleans text to plain ASCII).

The first row of the metrics, step 0, is the base model's loss on the new text before any training.
"""
from dataclasses import dataclass
from typing import Optional

from .checkpoint import load_checkpoint
from .pretrain import TextConfig, train_on_text
from .training import check_init_from, resolve_device, set_seed, skip_if_finished


@dataclass
class FinetuneConfig(TextConfig):
    init_from: str = "checkpoints/base.pt"  # the trained model to start from
    out_path: str = "checkpoints/finetuned.pt"
    max_iters: int = 1000  # a trained model needs far fewer steps than a new one
    eval_interval: int = 100
    warmup_iters: int = 50
    # learning_rate decides how far the model moves: a higher one learns the new text better and forgets more of
    # the old (the README has numbers)
    dropout: Optional[float] = None  # None keeps the base model's dropout rate


def finetune(cfg, on_eval=None):
    """ trains cfg.init_from further on cfg.data_path, keeps the checkpoint with the lowest val loss,
    returns (model, tokenizer). on_eval(row, model, tokenizer) is called at every evaluation, as in pretrain """
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    done = skip_if_finished(cfg, device)
    if done:
        return done
    check_init_from(cfg.init_from)
    model, tokenizer, _ = load_checkpoint(cfg.init_from, device, dropout=cfg.dropout)
    return train_on_text(cfg, model, tokenizer, device, stage='finetune', on_eval=on_eval)
