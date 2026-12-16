"""Comparing trained models: a table of checkpoints, their loss on any text, and their loss curves.

    python -m charlm results runs/*.pt                               # one row per model
    python -m charlm results runs/*.pt --data data/shakespeare.txt   # + each model's loss on that text
    python -m charlm results runs/*.pt --plot runs/curves.png        # + a chart of their validation loss

Training measures the loss per token, and a bpe token is several characters long, so models with different
tokenizers are compared by their loss per character: the loss per token divided by the characters per token.
"""
import os

import torch

from .checkpoint import load_checkpoint
from .data import read_jsonl
from .pretrain import load_splits
from .training import metrics_path, resolve_device

# line colors for the chart, in an order that keeps neighbours apart for colorblind readers
SERIES_COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']


VAL_FRACTION, MAX_TOKENS = 0.1, 1_000_000  # the part of a text file that text_loss measures


@torch.no_grad()
def text_loss(model, tokenizer, path, batch_size=64):
    """ the model's loss per character on the end of a text file: the last 10% of its tokens, which is what
    training holds out by default, up to a million tokens. It is read in consecutive windows of block_size tokens """
    data = load_splits([path], tokenizer, VAL_FRACTION, MAX_TOKENS)['val'].long()
    T = model.config.block_size
    n = (len(data) - 1) // T  # whole windows
    if n == 0:
        raise ValueError(f"the held-out end of {path} is shorter than the model's block_size {T}")
    x, y = data[:n * T].view(n, T), data[1:n * T + 1].view(n, T)  # the targets are the inputs shifted by one
    device = model.device
    model.eval()
    total = 0.0  # summed over every predicted token
    for i in range(0, n, batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        total += model(xb, yb)[1].item() * yb.numel()
    return total / len(tokenizer.decode(y.flatten().tolist()))


def compare(paths, data_paths=(), device='auto'):
    """ one row (a dict) per checkpoint: what it is, how it did in training, and its loss per character on the
    held-out end of each text file in data_paths. format_table(rows) is the table to print """
    device = resolve_device(device)
    for data in data_paths:
        if not os.path.isfile(data):
            raise SystemExit(f"error: --data takes text files, and {data} is not one")
    # the column of a text file is named after the file, or after its whole path when two files share a name
    names = [os.path.basename(data) for data in data_paths]
    columns = {data: f"on {name if names.count(name) == 1 else data}" for data, name in zip(data_paths, names)}
    rows = []
    for path in paths:
        model, tokenizer, meta = load_checkpoint(path, device)
        config = meta.get('config', {})
        trained_on = config.get('data_path')
        if data_paths and (config.get('val_fraction', VAL_FRACTION) < VAL_FRACTION
                           or 0 < config.get('max_val_chars', 0) < MAX_TOKENS):
            print(f"note: {path} held out less of its training text than is measured here (val_fraction "
                  f"{config.get('val_fraction')}, max_val_chars {config.get('max_val_chars')}); on a file it "
                  f"trained on, part of the measured text is text it has seen")
        row = {
            'model': path,
            'stage': meta.get('stage'),
            'data': os.path.basename(trained_on) if isinstance(trained_on, str) else None,
            'tokenizer': tokenizer.kind,
            'vocab': tokenizer.vocab_size,
            'params': f"{model.num_params() / 1e6:.2f}M",
            'step': meta.get('iter'),
            'val loss': meta.get('val_loss'),
            'per char': meta.get('val_loss_per_char'),
            'accuracy': meta.get('acc'),
        }
        if row['per char'] is None and meta.get('stage') == 'pretrain':
            row['per char'] = meta.get('val_loss')  # saved when every tokenizer was a char tokenizer
        for data in data_paths:
            try:
                row[columns[data]] = text_loss(model, tokenizer, data)
            except ValueError as e:  # e.g. the text has a character that the model's char tokenizer lacks
                print(f"note: {path} can't be measured on {data}: {e}")
        rows.append(row)
    return rows


def format_table(rows):
    """ the rows as an aligned text table; columns that are empty in every row are left out """
    columns = [c for c in dict.fromkeys(key for row in rows for key in row)
               if any(row.get(c) is not None for row in rows)]

    def cell(row, column):
        value = row.get(column)
        if value is None:
            return ''
        if column == 'accuracy':
            return f"{value:.1%}"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    widths = {c: max(len(c), *(len(cell(row, c)) for row in rows)) for c in columns}
    lines = ['  '.join(c.ljust(widths[c]) for c in columns)]
    lines += ['  '.join(cell(row, c).ljust(widths[c]) for c in columns) for row in rows]
    return '\n'.join(line.rstrip() for line in lines)


def plot_curves(rows, out):
    """ draw the validation loss per character of each pretrain and finetune run in rows (from compare) over its
    training steps, read from the *.metrics.jsonl file next to its checkpoint, and save the chart to out """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("--plot needs matplotlib: pip install matplotlib") from None
    paths = [row['model'] for row in rows if row['stage'] in ('pretrain', 'finetune')
             and os.path.exists(metrics_path(row['model']))]  # a checkpoint may have been moved without its log
    if not paths:
        print("note: nothing to plot; --plot draws the loss curves of pretrain and finetune runs, from the "
              "*.metrics.jsonl file next to each checkpoint")
        return
    if len(paths) > len(SERIES_COLORS):
        print(f"note: plotting the first {len(SERIES_COLORS)} of {len(paths)} runs; more lines can't be told apart")
    ink, grid = '#666666', '#e7e7e7'
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for path, color in zip(paths, SERIES_COLORS):
        log = read_jsonl(metrics_path(path))
        ax.plot([r['step'] for r in log], [r.get('val_loss_per_char', r['val_loss']) for r in log],
                color=color, linewidth=2, label=os.path.splitext(path)[0])
    ax.set_xlabel('training step', color=ink)
    ax.set_ylabel('validation loss per character', color=ink)
    ax.grid(axis='y', color=grid, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=ink)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#c2c2c2')
    ax.legend(frameon=False, labelcolor='#191919', loc='upper left', bbox_to_anchor=(1.0, 1.0))  # beside the plot
    fig.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"saved the loss curves of {len(paths[:len(SERIES_COLORS)])} run(s) to {out}")
