"""Watching and trying models in a Jupyter notebook (notebooks/playground.ipynb shows all of it).

    chart = LivePlot(prompt='ROMEO:')
    model, tokenizer = pretrain(cfg, on_eval=chart.track('char'))  # the chart redraws at every evaluation
    stream(model, tokenizer, 'ROMEO:')            # prints the text while the model writes it
    next_tokens(model, tokenizer, 'ROMEO:\\nWha')  # a chart of what the model expects next
    playground(model, tokenizer)                  # a text box, sliders and a button
    chat_box(model, tokenizer)                    # the same for a chat model

Needs matplotlib, and ipywidgets for the last two: pip install -e ".[notebook]"
"""
import html
import io
import math
import time

import torch
from IPython.display import HTML, Image, display
from matplotlib.figure import Figure
from torch.nn import functional as F

from .chat import chat
from .results import SERIES_COLORS
from .training import _get_rng_states, _set_rng_states

INK, MUTED, GRID = '#333333', '#666666', '#e7e7e7'


def _chart(title, width=8.0, height=3.6):
    """ an empty chart in the style of the README figures: (figure, axes) """
    fig = Figure(figsize=(width, height), dpi=144)
    ax = fig.subplots()
    ax.set_title(title, loc='left', color=INK, fontsize=11)
    ax.grid(axis='y', color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    return fig, ax


def _image(fig):
    """ the figure as a picture a notebook can show (and replace later) """
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    return Image(data=buffer.getvalue(), retina=True)


def _text_block(title, text):
    return HTML(f'<div style="color: {MUTED}; margin-top: 8px">{html.escape(title)}</div>'
                f'<pre style="white-space: pre-wrap; margin-top: 4px">{html.escape(text)}</pre>')


def sample(model, tokenizer, prompt='\n', max_new_tokens=200, temperature=0.8, top_k=None):
    """ the prompt and what the model writes after it, as text. torch's random numbers are left as they were
    found, so sampling in the middle of a training run doesn't change the run """
    rng = _get_rng_states()
    idx = torch.tensor([tokenizer.encode(prompt or '\n')], device=next(model.parameters()).device)
    out = model.generate(idx, max_new_tokens, temperature, top_k)
    _set_rng_states(rng)
    return tokenizer.decode(out[0].tolist())


def stream(model, tokenizer, prompt='\n', max_new_tokens=500, temperature=0.8, top_k=None):
    """ print the prompt and what the model writes after it, token by token while it is being written """
    idx = torch.tensor([tokenizer.encode(prompt or '\n')], device=next(model.parameters()).device)
    shown, flushed = tokenizer.decode(idx[0].tolist()), time.time()
    print(shown, end='', flush=True)

    def show(idx):
        nonlocal shown, flushed
        text = tokenizer.decode(idx[0].tolist())
        if text.endswith('\ufffd'):  # a byte or bpe token can be part of a character: wait for the rest of it
            return
        due = time.time() - flushed > 0.03  # a fast model writes more tokens than a notebook can show one by one
        print(text[len(shown):], end='', flush=due)
        shown, flushed = text, time.time() if due else flushed

    model.generate(idx, max_new_tokens, temperature, top_k, on_token=show)
    print(flush=True)


@torch.no_grad()
def next_tokens(model, tokenizer, prompt, top=10, temperature=1.0):
    """ a bar chart of the tokens the model finds most likely to come after prompt.
    Sampling draws the next token from exactly these probabilities; temperature below 1 sharpens them """
    ids = tokenizer.encode(prompt)[-model.config.block_size:]
    was_training = model.training
    model.eval()
    logits, _ = model(torch.tensor([ids], device=next(model.parameters()).device))
    model.train(was_training)
    probs, tokens = F.softmax(logits[0, -1].float() / temperature, dim=-1).topk(min(top, logits.shape[-1]))
    probs, labels = probs.tolist()[::-1], [repr(tokenizer.token_text(i)) for i in tokens.tolist()][::-1]

    fig, ax = _chart(f'after {prompt[-40:]!r}, the model expects', height=0.3 * len(labels) + 0.8)
    ax.barh(labels, probs, color=SERIES_COLORS[0], height=0.62)
    for y, p in enumerate(probs):
        ax.text(p, y, f' {p:.1%}', va='center', color=INK, fontsize=9)
    ax.grid(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_xticks([])
    ax.set_xlim(0, max(probs) * 1.15)
    ax.tick_params(axis='y', labelsize=10, labelcolor=INK)
    for label in ax.get_yticklabels():
        label.set_fontfamily('monospace')
    display(_image(fig))


class LivePlot:
    """ a chart of one metric over the training steps of one or more runs, redrawn while they train.
    track(name) returns the on_eval callback of a run; earlier runs stay on the chart, so runs can be compared.
    With a prompt, every evaluation also shows what the model writes after it, to watch the text improve """

    def __init__(self, metric='val_loss_per_char', label='validation loss per character (lower is better)',
                 prompt=None, sample_tokens=200, ylim=None):
        self.metric, self.label, self.prompt, self.sample_tokens = metric, label, prompt, sample_tokens
        self.ylim = ylim  # (bottom, top) of the chart; None fits it to the values
        self.runs = {}  # run name -> its (step, value) points

    def track(self, name):
        """ start (or restart) the run called name and show the chart here; returns its on_eval callback """
        if name not in self.runs and len(self.runs) == len(SERIES_COLORS):
            raise ValueError(f"a chart holds {len(SERIES_COLORS)} runs, more lines can't be told apart; "
                             f"start a new LivePlot()")
        points = self.runs[name] = []
        chart = display(self._draw(), display_id=True)
        text = display(HTML(''), display_id=True) if self.prompt else None

        def on_eval(row, model, tokenizer):
            if self.metric in row:
                points.append((row['step'], row[self.metric]))
                chart.update(self._draw())
            if text is not None:
                written = sample(model, tokenizer, self.prompt, self.sample_tokens)
                text.update(_text_block(f"{name}, after {row['step']:,} steps:", written))

        return on_eval

    def _draw(self):
        fig, ax = _chart(self.label)
        runs = [(name, points, color) for (name, points), color in zip(self.runs.items(), SERIES_COLORS) if points]
        for name, points, color in runs:
            steps, values = zip(*points)
            ax.plot(steps, values, color=color, linewidth=2, label=name, marker='o' if len(points) == 1 else None)
            ax.annotate(f'{values[-1]:.3f}', (steps[-1], values[-1]), xytext=(6, 0), textcoords='offset points',
                        va='center', color=INK, fontsize=9)
        values = [value for _, points, _ in runs for _, value in points]
        if self.ylim:
            ax.set_ylim(*self.ylim)
        elif values and 'loss' in self.metric:
            # an untrained model's loss is far above the rest: zoom in on the part where the runs differ
            low, high = min(values), max(values)
            ax.set_ylim(low - 0.04 * abs(low), max(min(high, 1.6 * low), 1.04 * low) + 0.01)
        ax.set_xlabel('training step', color=MUTED, fontsize=9)
        ax.margins(x=0.08)  # room for the number at the end of each line
        ax.set_xlim(left=0)
        if len(runs) > 1:  # the legend goes between the title and the chart, three names to a row
            rows = math.ceil(len(runs) / 3)
            ax.legend(loc='lower left', bbox_to_anchor=(-0.01, 1.0), ncol=3, frameon=False, fontsize=9,
                      labelcolor=INK, handlelength=1.4, columnspacing=1.6)
            ax.set_title(self.label, loc='left', color=INK, fontsize=11, pad=10 + 17 * rows)
        return _image(fig)


def playground(model, tokenizer, prompt='ROMEO:'):
    """ a text box, sliders and a button for letting a model continue any prompt (needs ipywidgets) """
    import ipywidgets as widgets
    wide = {'description_width': 'initial'}
    box = widgets.Textarea(value=prompt, description='prompt', layout=widgets.Layout(width='100%', height='70px'))
    temperature = widgets.FloatSlider(value=0.8, min=0.0, max=2.0, step=0.05, description='temperature', style=wide)
    top_k = widgets.IntSlider(value=0, min=0, max=100, description='top-k (0 = off)', style=wide)
    length = widgets.IntSlider(value=400, min=50, max=2000, step=50, description='tokens', style=wide)
    button = widgets.Button(description='Write', button_style='primary')
    output = widgets.Output()

    def write(_=None):
        output.clear_output()
        with output:
            stream(model, tokenizer, box.value, length.value, temperature.value, top_k.value or None)

    button.on_click(write)
    display(widgets.VBox([box, widgets.HBox([temperature, top_k, length, button]), output]))


def chat_box(model, tokenizer, message='What is 386 * 7?'):
    """ a text field and a button for asking a chat model (one trained with sft) a question (needs ipywidgets) """
    import ipywidgets as widgets
    box = widgets.Text(value=message, description='message', layout=widgets.Layout(width='70%'))
    button = widgets.Button(description='Ask', button_style='primary')
    output = widgets.Output()

    def ask(_=None):
        output.clear_output()
        with output:
            reasoning, answer = chat(model, tokenizer, box.value, return_reasoning=True)
            if reasoning:
                print(f'thinks:  {reasoning}')
            print(f'answers: {answer}')

    button.on_click(ask)
    display(widgets.VBox([widgets.HBox([box, button]), output]))
