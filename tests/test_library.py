"""The library interface: from_pretrained and save_pretrained, the trainers, and pipeline."""
import os

import pytest
import torch

from charlm import (DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, ModelConfig, SFTConfig, SFTTrainer, Tokenizer,
                    Trainer, TrainingArguments, Transformer, compare, load_checkpoint, pipeline, set_seed,
                    train_tokenizer)
from charlm import pipelines
from charlm.data import read_jsonl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, 'data', 'input.txt')


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True))


def new_model(tokenizer, dropout=0.0):
    return Transformer(ModelConfig(vocab_size=tokenizer.vocab_size, block_size=64, n_embd=32, n_head=2, n_layer=1,
                                   dropout=dropout))


@pytest.fixture
def texts(tmp_path):
    """ two small text files: the start and the end of the Shakespeare that comes with the repository """
    text = open(CORPUS).read()
    first, second = tmp_path / 'first.txt', tmp_path / 'second.txt'
    first.write_text(text[:200_000])
    second.write_text(text[-100_000:])
    return str(first), str(second)


def text_args(data, out, **options):
    return TrainingArguments(**{**dict(data_path=data, out_path=str(out), device='cpu', batch_size=4, max_iters=4,
                                       eval_interval=2, eval_iters=2, sample_tokens=0, patience=0), **options})


@pytest.mark.parametrize('kind', ['char', 'bpe'])
def test_train_save_load_finetune_and_generate(kind, texts, tmp_path, capsys):
    first, second = texts
    base, tuned = str(tmp_path / 'base.pt'), str(tmp_path / 'tuned.pt')
    set_seed(0)
    tokenizer = train_tokenizer(kind, files=first, vocab_size=300)
    text = open(first).read()  # the same tokenizer from the file, from its text and from a list of texts
    assert tokenizer.kind == kind and all(train_tokenizer(kind, texts, 300).to_dict() == tokenizer.to_dict()
                                          for texts in (text, [text]))
    model = new_model(tokenizer)

    rows = []
    metrics = Trainer(model, tokenizer, text_args(first, base), on_eval=lambda row, *_: rows.append(row)).train()
    assert [row['step'] for row in rows] == [0, 2, 4]
    best = min(rows, key=lambda row: row['val_loss'])
    assert metrics == {'stage': 'pretrain', 'iter': best['step'], 'val_loss': best['val_loss'],
                       'val_loss_per_char': best['val_loss_per_char']}
    assert not model.training  # ready to use

    # the trained object and the saved file hold the same model, and a file gives back both parts
    loaded = Transformer.from_pretrained(base, device='cpu')
    assert same_weights(model, loaded) and loaded.config == model.config and not loaded.training
    assert Tokenizer.from_pretrained(base).to_dict() == tokenizer.to_dict()
    assert Transformer.from_pretrained(base, device='cpu', dropout=0.3).config.dropout == 0.3
    copy = str(tmp_path / 'copy.pt')
    model.save_pretrained(copy, tokenizer)
    assert same_weights(model, Transformer.from_pretrained(copy, device='cpu'))
    assert Tokenizer.from_pretrained(copy).to_dict() == tokenizer.to_dict()

    # training a trained model on other text is fine-tuning; the first row is the base model on the new text
    metrics = Trainer(loaded, tokenizer, text_args(second, tuned, learning_rate=1e-3)).train()
    assert metrics['stage'] == 'finetune' and not same_weights(model, loaded)
    assert [(row['stage'], row['data']) for row in compare([base, tuned])] == [('pretrain', 'first.txt'),
                                                                               ('finetune', 'second.txt')]
    # ...and so is training the same object again
    assert Trainer(model, tokenizer, text_args(second, tmp_path / 'again.pt')).train()['stage'] == 'finetune'

    generate = pipeline('text-generation', tuned, device='cpu')
    torch.manual_seed(1)
    text = generate('ROMEO:', max_new_tokens=30)
    assert text.startswith('ROMEO:') and len(tokenizer.encode(text)) > 10
    torch.manual_seed(1)
    assert pipeline('text-generation', loaded, tokenizer)('ROMEO:', max_new_tokens=30) == text
    capsys.readouterr()
    torch.manual_seed(1)
    generate.stream('ROMEO:', max_new_tokens=30)  # prints the same text while it is written
    assert capsys.readouterr().out == text + '\n'
    assert generate('', max_new_tokens=3, temperature=0) == generate('\n', max_new_tokens=3, temperature=0)


@pytest.mark.parametrize('kind', ['byte', 'bpe'])
def test_stream_waits_for_whole_characters(kind, monkeypatch):
    """ an untrained byte model writes random bytes; a character is only printed once all its bytes are there """
    torch.manual_seed(0)
    tokenizer = train_tokenizer(kind, [open(CORPUS).read()[:20_000]], 300)
    generate = pipeline('text-generation', new_model(tokenizer), tokenizer)
    torch.manual_seed(2)
    full = generate('é', max_new_tokens=80, temperature=1.0)
    printed = []
    monkeypatch.setattr(pipelines, 'print', lambda *args, **options: printed.append(''.join(args)), raising=False)
    torch.manual_seed(2)
    generate.stream('é', max_new_tokens=80, temperature=1.0)
    assert ''.join(printed) == full and '\ufffd' in full
    pieces = printed[:-1]  # all but the rest that is printed when the model is done
    assert len(pieces) > 20 and not any(piece.endswith('\ufffd') for piece in pieces)


def test_chat_trainers_and_pipeline(texts, tmp_path):
    """ base model -> SFT with reasoning -> DPO and GRPO, each on the model object the step before trained """
    corpus, _ = texts
    set_seed(0)
    tokenizer = train_tokenizer('char', files=corpus)
    model = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size, block_size=128, n_embd=32, n_head=2, n_layer=1,
                                    dropout=0.2))  # 128 tokens: room for a question and a reply with its reasoning
    Trainer(model, tokenizer, text_args(corpus, tmp_path / 'base.pt')).train()

    chat = dict(corpus_path=corpus, device='cpu', eval_per_task=2, max_new_tokens=100)
    rows = []
    metrics = SFTTrainer(model, tokenizer, SFTConfig(
        out_path=str(tmp_path / 'sft.pt'), n_train=32, n_val=8, batch_size=4, max_iters=2, eval_interval=1,
        reasoning=True, tasks=['reverse', 'sub'], **chat), on_eval=lambda row, *_: rows.append(row)).train()
    assert metrics['stage'] == 'sft' and 'acc' in metrics and len(rows) == 3
    # the reasoning tokens were added to the objects that were passed in
    assert tokenizer.has_reasoning_tokens and model.config.vocab_size == tokenizer.vocab_size == 102
    sft_model, sft_tokenizer, _ = load_checkpoint(str(tmp_path / 'sft.pt'))
    assert same_weights(model, sft_model) and sft_tokenizer.to_dict() == tokenizer.to_dict()

    dpo_args = DPOConfig(out_path=str(tmp_path / 'dpo.pt'), n_pairs=6, batch_size=2, max_iters=2, eval_interval=1,
                         tasks=['sub'], nll_coef=1.0, resume=True, **chat)
    metrics = DPOTrainer(model, tokenizer, dpo_args).train()
    assert metrics['stage'] == 'dpo' and len(read_jsonl(tmp_path / 'dpo.pairs.jsonl')) == 6
    assert same_weights(model, Transformer.from_pretrained(str(tmp_path / 'dpo.pt'), device='cpu'))
    assert not same_weights(model, sft_model)  # the reference was a copy: training the model left it alone
    # DPO trains without dropout (the option's default), whatever rate the model came with
    assert sft_model.config.dropout == 0.2 and model.config.dropout == 0.0
    assert all(m.p == 0.0 for m in model.modules() if isinstance(m, torch.nn.Dropout))
    assert all(block.sa.attn_dropout == 0.0 for block in model.blocks)
    again = Transformer.from_pretrained(str(tmp_path / 'sft.pt'), device='cpu')  # a finished run loads into it
    assert DPOTrainer(again, tokenizer, dpo_args).train() == metrics
    assert same_weights(again, model) and again.config == model.config

    # GRPO with the SFT model as the reference: the KL penalty pulls the DPO model back towards it
    grpo_args = GRPOConfig(out_path=str(tmp_path / 'grpo.pt'), batch_size=2, group_size=2, max_iters=2,
                           eval_interval=1, tasks=['sub'], kl_coef=1.0, **chat)
    before = Transformer.from_pretrained(str(tmp_path / 'dpo.pt'), device='cpu')
    metrics = GRPOTrainer(model, tokenizer, grpo_args, ref_model=sft_model).train()
    assert metrics['stage'] == 'grpo' and metrics['kl'] > 0 and not same_weights(model, before)
    assert same_weights(sft_model, load_checkpoint(str(tmp_path / 'sft.pt'))[0])  # the reference is frozen
    with pytest.raises(ValueError, match="reference model's vocabulary"):
        GRPOTrainer(model, tokenizer, grpo_args, ref_model=Transformer.from_pretrained(str(tmp_path / 'base.pt'),
                                                                                       device='cpu')).train()

    ask = pipeline('chat', model, tokenizer)
    assert isinstance(ask('What is 5 - 3?'), str)
    reasoning, answer = ask('What is 5 - 3?', return_reasoning=True)
    assert isinstance(reasoning, str) and isinstance(answer, str)
    assert pipeline('chat', str(tmp_path / 'grpo.pt'), device='cpu')('What is 5 - 3?') == ask('What is 5 - 3?')
    with pytest.raises(ValueError, match='text-generation, chat'):
        pipeline('translation', model, tokenizer)
    with pytest.raises(ValueError, match='needs its tokenizer'):
        pipeline('chat', model)


def test_resume_continues_an_interrupted_run_and_loads_a_finished_one(texts, tmp_path):
    corpus, _ = texts

    def build():
        set_seed(0)
        tokenizer = train_tokenizer('char', files=corpus)
        return new_model(tokenizer, dropout=0.1), tokenizer

    def args(name, **options):
        return text_args(corpus, tmp_path / f'{name}.pt', **{'max_iters': 8, **options})

    full, tokenizer = build()
    Trainer(full, tokenizer, args('full')).train()

    def stop_at_step_4(row, model, tokenizer):
        if row['step'] == 4:
            raise KeyboardInterrupt

    model, tokenizer = build()
    with pytest.raises(KeyboardInterrupt):
        Trainer(model, tokenizer, args('resumed'), on_eval=stop_at_step_4).train()
    assert (tmp_path / 'resumed.state.pt').exists()
    # a new session: the model is built again and the trainer picks the run up where its last state was saved
    model, tokenizer = build()
    metrics = Trainer(model, tokenizer, args('resumed', resume=True)).train()
    assert same_weights(model, full) and not (tmp_path / 'resumed.state.pt').exists()
    rows = [[{k: v for k, v in row.items() if k != 'time'} for row in read_jsonl(tmp_path / f'{name}.metrics.jsonl')]
            for name in ('full', 'resumed')]
    assert rows[0] == rows[1] and [row['step'] for row in rows[0]] == [0, 2, 4, 6, 8]

    # run again with resume: nothing is trained, and the new model object gets the finished weights
    mtime = os.path.getmtime(tmp_path / 'resumed.pt')
    model, tokenizer = build()
    assert not same_weights(model, full)
    assert Trainer(model, tokenizer, args('resumed', resume=True)).train() == metrics
    assert same_weights(model, full) and os.path.getmtime(tmp_path / 'resumed.pt') == mtime
    with pytest.raises(ValueError, match='max_iters'):  # other settings would be another run
        Trainer(model, tokenizer, args('resumed', resume=True, max_iters=9)).train()
    other = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size, block_size=64, n_embd=16, n_head=2, n_layer=1))
    with pytest.raises(ValueError, match='another model or tokenizer'):
        Trainer(other, tokenizer, args('resumed', resume=True)).train()

    # a finished SFT run that added the reasoning tokens is loaded into a base model that doesn't have them yet
    chat = SFTConfig(out_path=str(tmp_path / 'sft.pt'), corpus_path=corpus, device='cpu', n_train=16, n_val=4,
                     batch_size=4, max_iters=1, eval_interval=1, eval_per_task=0, reasoning=True, tasks=['reverse'],
                     resume=True)
    trained = Transformer.from_pretrained(str(tmp_path / 'full.pt'), device='cpu')
    SFTTrainer(trained, tokenizer, chat).train()
    assert tokenizer.vocab_size == 102
    model, tokenizer = Transformer.from_pretrained(str(tmp_path / 'full.pt'), device='cpu'), build()[1]
    assert tokenizer.vocab_size == 100
    SFTTrainer(model, tokenizer, chat).train()
    assert same_weights(model, trained) and tokenizer.has_reasoning_tokens and model.config.vocab_size == 102
