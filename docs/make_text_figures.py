"""Draws the README figures of the tokenizer comparison and of fine-tuning.

    pip install matplotlib
    python docs/make_text_figures.py

The curves come from the *.metrics.jsonl logs of these runs, in checkpoints/example/ and its experiments/ folder
(only the WikiText model itself, wikitext.pt, is in the repository). E is configs/example/pretrain.json and W is
configs/example/pretrain_wikitext.json:

    tokenizer_char        pretrain --config E
    tokenizer_bpe512      pretrain --config E --set tokenizer=bpe vocab_size=512
    tokenizer_bpe1024     pretrain --config E --set tokenizer=bpe vocab_size=1024
    ../wikitext           pretrain --config W
    wikitext_bpe1024      pretrain --config W --set tokenizer=bpe vocab_size=1024
    finetune_lr1e-3       finetune --config configs/example/finetune.json
    finetune_lr3e-4, finetune_lr1e-4          the same with learning_rate=3e-4 min_lr=3e-5 (1e-4 and 1e-5)
    finetune_long         the same with max_iters=3000 eval_interval=250
    scratch_100k          pretrain --config E --set data_path=data/shakespeare_100k.txt eval_interval=100
    finetune_100k_lr...   finetune --config configs/example/finetune.json --set data_path=data/shakespeare_100k.txt
                          and the three learning rates

data/shakespeare_100k.txt is the start of data/input.txt:
python -m charlm prepare-data files --files data/input.txt --max-chars 100000 --out data/shakespeare_100k.txt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figures import OUT, THEMES, axis_label, legend, line, new_figure, panel_title, read_metrics, save  # noqa: E402
from make_figures import thousands  # noqa: E402


def curve(name, key='val_loss_per_char', skip_first=True):
    """ (steps, values) of one run; step 0 (an untrained model's loss, far above the rest) is left out """
    rows = read_metrics(f'experiments/{name}.metrics.jsonl')[1 if skip_first else 0:]
    return [r['step'] for r in rows], [r[key] for r in rows]


def best(values):
    return min(range(len(values)), key=values.__getitem__)


def tokenizers(t):
    # (label, run on Tiny Shakespeare, run on WikiText-2); a tokenizer keeps its color in both panels
    runs = [('char', 'tokenizer_char', '../wikitext'), ('bpe, 512 tokens', 'tokenizer_bpe512', None),
            ('bpe, 1,024 tokens', 'tokenizer_bpe1024', 'wikitext_bpe1024')]
    fig, axes = new_figure(t, 'One model, three tokenizers, two texts',
                           'Validation loss per character; lower is better. A dot marks the checkpoint each run '
                           'kept.', ncols=2, top=0.66, wspace=0.16)
    fig.subplots_adjust(right=0.96)
    legend(fig, t, [label for label, _, _ in runs], y=0.83)
    for ax, column, title in zip(axes, (1, 2), ('Tiny Shakespeare (1.1M characters)',
                                                'WikiText-2 (10.4M characters)')):
        for run, color in zip(runs, t['series']):
            if run[column] is None:
                continue
            x, y = curve(run[column])
            line(ax, t, x, y, color, dot=False)
            i = best(y)
            ax.plot(x[i], y[i], 'o', ms=7, mfc=color, mec=t['surface'], mew=1.5, zorder=4)
            ax.annotate(f'{y[i]:.3f}', (x[i], y[i]), xytext=(0, -13), textcoords='offset points', ha='center',
                        color=t['ink2'], fontsize=8.5)
        panel_title(ax, t, title)
        ax.set_ylim(1.1, 2.1)
        ax.set_yticks([1.2, 1.4, 1.6, 1.8, 2.0])
        ax.set_xlim(0, 4200)
        thousands(ax)
        axis_label(ax, t, x='training step')
    axes[1].set_yticklabels([])
    axis_label(axes[0], t, y='cross-entropy per character')
    return fig


def finetuning(t):
    fig, (ax,) = new_figure(t, 'Fine-tuning starts ahead and stays ahead',
                            'Validation loss per character on Tiny Shakespeare; lower is better. A dot marks the '
                            'checkpoint each run kept.')
    runs = [('trained from scratch', 'tokenizer_char', True),
            ('fine-tuned from the WikiText-2 model, 1,000 steps', 'finetune_lr1e-3', False),
            ('fine-tuned, 3,000 steps', 'finetune_long', False)]
    legend(fig, t, [label for label, _, _ in runs], y=0.83)
    for (_, name, above), color in zip(runs, t['series']):
        x, y = curve(name, skip_first=name == 'tokenizer_char')  # fine-tuning starts from a trained model
        line(ax, t, x, y, color, dot=False)
        i = best(y)
        ax.plot(x[i], y[i], 'o', ms=7, mfc=color, mec=t['surface'], mew=1.5, zorder=4)
        ax.annotate(f'{y[i]:.3f}', (x[i], y[i]), xytext=(0, 9 if above else -14), textcoords='offset points',
                    ha='center', color=t['ink2'], fontsize=8.5)
    ax.set_ylim(1.3, 2.5)
    ax.set_xlim(0, 4000)
    thousands(ax)
    axis_label(ax, t, x='training step on Shakespeare', y='cross-entropy per character')
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    for theme_name, t in THEMES.items():
        save(tokenizers(t), 'tokenizers', theme_name)
        save(finetuning(t), 'finetuning', theme_name)
    print(f"wrote figures to {OUT}")


if __name__ == '__main__':
    main()
