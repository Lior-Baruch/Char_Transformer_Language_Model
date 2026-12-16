"""charlm/notebook.py (the live chart, streaming, the widgets) and notebooks/playground.ipynb."""
import ast
import importlib
import json
import os

import pytest
import torch

pytest.importorskip('IPython')
pytest.importorskip('matplotlib')

from charlm import ModelConfig, PretrainConfig, Transformer, pretrain, train_tokenizer  # noqa: E402
from charlm import notebook  # noqa: E402
from charlm.data import read_jsonl  # noqa: E402
from charlm.results import SERIES_COLORS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, 'data', 'input.txt')
PNG = b'\x89PNG'


class Handle:
    """ stands in for the handle a notebook returns for a displayed output: keeps what it is updated with """

    def __init__(self, first):
        self.shown = [first]

    def update(self, obj):
        self.shown.append(obj)


@pytest.fixture
def displayed(monkeypatch):
    """ everything notebook.py displays during a test, as a list of handles """
    handles = []

    def display(obj, display_id=False):
        handles.append(Handle(obj))
        return handles[-1]

    monkeypatch.setattr(notebook, 'display', display)
    return handles


def model_and_tokenizer(kind='char'):
    torch.manual_seed(0)
    tokenizer = train_tokenizer(kind, [open(CORPUS).read()[:20_000]], 300)
    model = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size, block_size=32, n_embd=32, n_head=2, n_layer=1,
                                    dropout=0.0))
    return model, tokenizer


def test_stream_prints_what_generate_writes(capsys):
    model, tokenizer = model_and_tokenizer()
    torch.manual_seed(1)
    expected = tokenizer.decode(model.generate(torch.tensor([tokenizer.encode('ROMEO:')]), 50)[0].tolist())
    torch.manual_seed(1)
    notebook.stream(model, tokenizer, 'ROMEO:', max_new_tokens=50, temperature=1.0)
    assert capsys.readouterr().out == expected + '\n'
    torch.manual_seed(1)  # sample returns the same text instead of printing it, and takes the same settings
    assert notebook.sample(model, tokenizer, 'ROMEO:', 50, temperature=1.0) == expected


@pytest.mark.parametrize('kind', ['byte', 'bpe'])
def test_stream_waits_for_whole_characters(kind, capsys):
    """ an untrained byte model writes random bytes; a character is only printed once all its bytes are there """
    model, tokenizer = model_and_tokenizer(kind)
    torch.manual_seed(2)
    full = tokenizer.decode(model.generate(torch.tensor([tokenizer.encode('é')]), 80)[0].tolist())
    torch.manual_seed(2)
    notebook.stream(model, tokenizer, 'é', max_new_tokens=80, temperature=1.0)
    printed = capsys.readouterr().out
    assert printed.startswith('é') and full.startswith(printed.rstrip('\n'))
    assert len(printed) > len(full) - 4  # only an unfinished character at the very end may be missing


def test_sampling_at_every_evaluation_leaves_the_run_unchanged(tmp_path, displayed):
    """ LivePlot samples text in the middle of training; the run must go on as if it had not """
    def run(name, on_eval=None):
        cfg = PretrainConfig(data_path=CORPUS, out_path=str(tmp_path / f'{name}.pt'), device='cpu', batch_size=8,
                             max_iters=12, eval_interval=4, eval_iters=2, sample_tokens=0,
                             model=ModelConfig(block_size=32, n_embd=32, n_head=2, n_layer=1, dropout=0.2))
        model, _ = pretrain(cfg, on_eval=on_eval)
        return model, [(row['step'], row['train_loss'], row['val_loss']) for row in
                       read_jsonl(tmp_path / f'{name}.metrics.jsonl')]

    plain_model, plain = run('plain')
    chart = notebook.LivePlot(prompt='ROMEO:', sample_tokens=20)
    live_model, live = run('live', chart.track('char'))
    assert live == plain and len(live) == 4
    assert all(torch.equal(a, b) for a, b in zip(plain_model.state_dict().values(), live_model.state_dict().values()))

    picture, text = displayed
    assert len(picture.shown) == 1 + 4 and all(image.data.startswith(PNG) for image in picture.shown)
    assert len(text.shown) == 1 + 4 and 'char, after 12 steps' in text.shown[-1].data
    assert 'ROMEO:' in text.shown[-1].data
    assert chart.runs['char'] == [(step, val) for step, _, val in live]  # char: one token is one character


def test_live_plot_compares_runs_and_other_metrics(displayed):
    chart = notebook.LivePlot(metric='acc', label='accuracy', ylim=(0, 1))
    for name in ('first', 'second'):
        on_eval = chart.track(name)
        for step in range(0, 50, 10):
            on_eval({'step': step, 'acc': step / 50, 'val_loss': 1.0}, None, None)
        on_eval({'step': 50}, None, None)  # a row without the metric adds no point
    assert chart.runs == {name: [(s, s / 50) for s in range(0, 50, 10)] for name in ('first', 'second')}
    assert len(displayed) == 2 and displayed[-1].shown[-1].data.startswith(PNG)  # no prompt: no text below
    chart.track('first')  # running a cell again starts its run over and keeps the others
    assert chart.runs['first'] == [] and len(chart.runs['second']) == 5
    for i in range(len(SERIES_COLORS) - 2):
        chart.track(f'run {i}')
    with pytest.raises(ValueError, match='new LivePlot'):
        chart.track('one too many')


def test_next_tokens_draws_the_most_likely_tokens(displayed):
    model, tokenizer = model_and_tokenizer('bpe')
    model.train()
    notebook.next_tokens(model, tokenizer, 'ROMEO:\nWhat', top=5)
    assert displayed[0].shown[0].data.startswith(PNG) and model.training
    notebook.next_tokens(model, tokenizer, 'x' * 100, top=10_000)  # longer than the context, more than the vocabulary
    assert len(displayed) == 2


def test_widgets_write_and_answer(displayed, capsys):
    widgets = pytest.importorskip('ipywidgets')
    model, tokenizer = model_and_tokenizer()

    def button(widget):  # the one button somewhere inside a displayed box
        if isinstance(widget, widgets.Button):
            return widget
        return next((b for b in map(button, getattr(widget, 'children', ())) if b), None)

    notebook.playground(model, tokenizer, prompt='JULIET:')
    button(displayed[0].shown[0]).click()
    assert 'JULIET:' in capsys.readouterr().out  # outside a notebook, the output widget prints to the terminal
    notebook.chat_box(model, tokenizer, message='Reverse the word: love')
    button(displayed[1].shown[0]).click()
    assert 'answers:' in capsys.readouterr().out


def test_playground_notebook_is_clean_and_matches_the_library():
    with open(os.path.join(ROOT, 'notebooks', 'playground.ipynb'), encoding='utf-8') as f:
        cells = json.load(f)['cells']
    code = [cell for cell in cells if cell['cell_type'] == 'code']
    assert len(code) > 10
    for cell in code:
        assert cell['outputs'] == [] and cell['execution_count'] is None  # committed without outputs
        tree = ast.parse(''.join(cell['source']))  # every cell is valid Python
        for node in ast.walk(tree):  # and everything it imports from the library exists
            if isinstance(node, ast.ImportFrom) and node.module.split('.')[0] == 'charlm':
                module = importlib.import_module(node.module)
                assert all(hasattr(module, alias.name) for alias in node.names), ast.unparse(node)
