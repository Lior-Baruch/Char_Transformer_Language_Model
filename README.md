# A Small Transformer Language Model

[![tests](https://github.com/Lior-Baruch/Char_Transformer_Language_Model/actions/workflows/tests.yml/badge.svg)](https://github.com/Lior-Baruch/Char_Transformer_Language_Model/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lior-Baruch/Char_Transformer_Language_Model/blob/master/notebooks/colab_pipeline.ipynb)

A small, readable PyTorch library (`charlm`) for training a GPT-style transformer on any text and looking at what comes out. It is used the way Hugging Face's libraries are: a model and a tokenizer that you build or load with `from_pretrained`, a `Trainer` that trains them, and a `pipeline` that runs them.

1. **Train a base model** on any text, with a `char`, `byte` or `bpe` tokenizer. The text can be the Shakespeare that comes with the repository, a dataset that `load_dataset` downloads, or your own files.
2. **See the results.** Every run logs its losses. `compare` puts any models side by side in a table and measures each of them on any text, `plot_curves` draws their loss curves, and a `pipeline` shows what a model writes.
3. **Fine-tune** a trained model on new text, so it starts from what it already knows.
4. **Turn it into a chat model** with supervised fine-tuning (SFT), preference tuning (DPO) and reinforcement learning (GRPO), up to a model that reasons step by step.

Everything below runs on a laptop CPU, and the same code uses a GPU when there is one. The project began as a character-level model of Shakespeare. That is where the name `charlm` comes from, and it is still the default.

**Contents:** [Install](#install) · [Quick start](#quick-start) · [Notebook](#play-with-it-in-a-notebook) · [Train a base model](#train-a-base-model) · [See the results](#see-the-results) · [Fine-tune a model](#fine-tune-a-model-on-new-text) · [Chat models](#from-a-base-model-to-a-chat-model) · [The library at a glance](#the-library-at-a-glance) · [Command line](#the-command-line) · [How it works](#how-it-works) · [Experiment ideas](#experiment-ideas) · [Project layout](#project-layout)

## Install

The only dependency is [PyTorch](https://pytorch.org/) (plus `matplotlib` for the charts).

```bash
pip install -e .          # installs the `charlm` package, from the repository root
```

## Quick start

The repository comes with trained example models, so you can look before you train. A `pipeline` is a saved model as a function:

```python
from charlm import pipeline

generate = pipeline("text-generation", "checkpoints/example/base.pt")
print(generate("ROMEO:", max_new_tokens=300))

ask = pipeline("chat", "checkpoints/example/sft_reasoning.pt")
print(ask("What is 386 * 7?"))  # 2702
```

Then train your own. A tokenizer is made for the text, a model for the tokenizer, and a `Trainer` trains the two:

```python
from charlm import ModelConfig, Trainer, TrainingArguments, Transformer, train_tokenizer

tokenizer = train_tokenizer("char", files="data/input.txt")  # or "byte", or "bpe" with vocab_size=512
model = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size, n_layer=4, n_embd=192, n_head=4, block_size=128,
                                dropout=0.1))

# the Shakespeare in data/input.txt: ~35 min on 4 CPU cores (max_iters=300 for a quick look)
args = TrainingArguments(data_path="data/input.txt", out_path="runs/char.pt", max_iters=4000, eval_interval=250,
                         eval_iters=50, learning_rate=1e-3, min_lr=1e-4)
Trainer(model, tokenizer, args).train()

print(pipeline("text-generation", model, tokenizer)("ROMEO:"))
```

`train()` trains the model in place, keeps the best version of it in `runs/char.pt` and writes the metrics of the run next to it (`runs/char.metrics.jsonl`). From that file, the model comes back at any time, for example to continue training it on other text:

```python
from charlm import Tokenizer

model = Transformer.from_pretrained("runs/char.pt")
tokenizer = Tokenizer.from_pretrained("runs/char.pt")

args = TrainingArguments(data_path="my_text.txt", out_path="runs/mine.pt", max_iters=1000, eval_interval=100)
Trainer(model, tokenizer, args).train()  # a trained model: this is fine-tuning
```

And to compare what you trained:

```python
from charlm import compare, format_table, plot_curves

rows = compare(["runs/char.pt", "runs/mine.pt"])
print(format_table(rows))             # one row per model: tokenizer, size, step, validation loss
plot_curves(rows, "runs/curves.png")  # their loss curves in one chart
```

Every option of a run is a field of its arguments object; `print(TrainingArguments())` lists them all with their defaults. With `resume=True`, a run that was interrupted continues where it stopped when the same code runs again.

<details>
<summary>Resuming, in detail</summary>

Every kind of training saves its full state at each evaluation (`*.state.pt`, deleted when the run finishes; `state_every=N` saves it every N evaluations instead, for big models). On a CPU it continues exactly where it left off, bit for bit. On a GPU the random-number state is restored too, but some GPU operations aren't deterministic, so the numbers can differ slightly. With `resume=True`, a run that already finished with the same settings is not trained again: the trainer loads the finished model into the model it was given. So a whole script or notebook can simply be run again after a crash. If the settings changed, resuming stops with an error instead of mixing two different runs (or keeping a finished model trained with other settings): delete the old files, or set `resume=False`, to train again.

</details>

## Play with it in a notebook

[`notebooks/playground.ipynb`](notebooks/playground.ipynb) does all of this on your own computer, live:

- A chart of the loss and a sample of the model's writing update while it trains.
- Text appears while the model writes it, and a text box with sliders lets you try prompts and temperatures.
- It trains a model, compares tokenizers on one chart, fine-tunes a Wikipedia model on Shakespeare and makes a chat model.

It is made for a computer with an NVIDIA GPU; its `tiny` and `small` model sizes also run on a CPU.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132   # PyTorch with CUDA (see pytorch.org for other builds)
pip install -e ".[notebook]"                                           # adds matplotlib, ipywidgets and JupyterLab
jupyter lab notebooks/playground.ipynb
```

The live parts are in `charlm/notebook.py` and work in your own notebooks too. Every trainer takes `on_eval`, a function that is called with the metrics, the model and the tokenizer at each evaluation:

```python
from charlm.notebook import LivePlot, next_tokens, playground

chart = LivePlot(prompt="ROMEO:")
Trainer(model, tokenizer, args, on_eval=chart.track("my run")).train()  # the chart redraws at every evaluation

pipeline("text-generation", model, tokenizer).stream("ROMEO:")  # prints the text while the model writes it
next_tokens(model, tokenizer, "ROMEO:\nWha")                    # a chart of the tokens it expects next
playground(model, tokenizer)                                    # a text box, sliders and a button
```

## Train a base model

A base model learns to predict the next token of a text. Three things are yours to choose: the data, the tokenizer and the size of the model.

### The data

`data_path` (and the `files` of `train_tokenizer`) can be a file, a directory of `.txt` files, a pattern like `"data/*.txt"`, or a list of these. The last 10% of each file is held out for validation (`val_fraction`). `load_dataset` downloads a corpus, cleans it to plain ASCII (curly quotes become straight ones, accents are dropped, and so on), so it suits every tokenizer, and returns the path of the text file:

| `load_dataset(...)` | text | size |
|---|---|---|
| `"tiny_shakespeare"` | some of Shakespeare's plays; this is `data/input.txt`, which is already here | 1.1M characters |
| `"shakespeare"` | the complete works, from Project Gutenberg | 5.4M |
| `"wikitext2"` | about 600 Wikipedia articles ([WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)) | 10.4M |
| `"tinystories"` | 2.7M short stories in simple English ([TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)) | 2.2 GB |
| `"files", out=..., files=[...]` | your own text files, joined into one | |

```python
from charlm import load_dataset

wiki = load_dataset("wikitext2")                             # -> "data/wikitext2.txt"
stories = load_dataset("tinystories", max_chars=50_000_000)  # just the first 50M characters
mine = load_dataset("files", out="data/mine.txt", files=["notes.txt", "letters.txt"])

tokenizer = train_tokenizer("char", files=wiki)
args = TrainingArguments(data_path=wiki, out_path="runs/wiki.pt")
```

The data is streamed, so it is never held in memory whole, and calling it again skips the download. Your own files don't have to go through `load_dataset`: any UTF-8 text works as `data_path`.

### The tokenizer

The tokenizer sets how the text becomes tokens, the units the model reads and predicts. `train_tokenizer(kind, files=...)` makes one for a text:

| `kind` | a token is | vocabulary | text it can encode |
|---|---|---|---|
| `char` | one character | printable ASCII, plus every other character in the training text | only those characters |
| `byte` | one UTF-8 byte | always the same 256 | anything |
| `bpe` | a piece of a word, learned from the training text | `vocab_size` (1,024 unless you set it) | anything |

Byte-pair encoding starts from the bytes and keeps turning the most frequent pair of neighbouring tokens into a new token, until it has `vocab_size` of them. Common words end up as one token and rare ones are spelled in pieces. This is what a tokenizer with 512 tokens, learned from Tiny Shakespeare, makes of a sentence:

```python
tokenizer = train_tokenizer("bpe", files="data/input.txt", vocab_size=512)
ids = tokenizer.encode("To be, or not to be: that is the question.")
print("|".join(tokenizer.token_text(i) for i in ids))  # 42 characters, 17 tokens:
# To| be|,| |or| not| to| be|:| that| is| the| |qu|est|ion|.
```

A saved model keeps its tokenizer: `Tokenizer.from_pretrained("runs/bpe.pt")`.

**Which one is better?** That depends on how much text there is. Here is the example model (4 layers, 192-dim, 128 tokens of context) trained on two texts with different tokenizers and nothing else changed:

| trained on | tokenizer | characters per token | checkpoint kept at step | val loss per token | val loss per character |
|---|---|---|---|---|---|
| Tiny Shakespeare (1.1M characters) | `char` | 1.00 | 3,000 | 1.476 | **1.476** |
| | `bpe`, 512 tokens | 1.91 | 1,500 | 2.865 | 1.497 |
| | `bpe`, 1,024 tokens | 2.36 | 750 | 3.534 | 1.500 |
| WikiText-2 (10.4M characters) | `char` | 1.00 | 4,000 | 1.373 | 1.373 |
| | `bpe`, 1,024 tokens | 2.50 | 4,000 | 3.089 | **1.237** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/tokenizers_dark.png">
  <img alt="Two line charts of validation loss per character over training steps. On Tiny Shakespeare the two bpe models fall faster than the char model but stop improving early, at 1.500 (step 750, 1,024 tokens) and 1.497 (step 1,500, 512 tokens), while the char model keeps falling to 1.476 at step 3,000. On WikiText-2 the bpe model with 1,024 tokens is below the char model at every step and ends at 1.237 against 1.373 after 4,000 steps, both still falling." src="docs/figures/tokenizers.png">
</picture>

- **On a small text, the characters win, narrowly.** The bpe models learn faster at first: a token carries about two characters, so the same 128 tokens of context reach twice as far back. But they also have less to learn from, since the same text is only 411,000 tokens of the 1,024-token vocabulary. They start to memorize it after 750 and 1,500 steps, and the character model, which keeps improving until step 3,000, ends slightly ahead.
- **On ten times more text, bpe wins clearly.** There is enough text for the bigger vocabulary, nothing overfits within 4,000 steps, and the bpe model predicts the same text 10% better per character (1.237 against 1.373).
- `byte` is not in the table because on plain ASCII text like these two it makes exactly the tokens of `char`, one per character. It differs on text with other characters, which it can always encode.

Each run is the `pretrain` [command](#the-command-line) with `configs/example/pretrain.json` or `configs/example/pretrain_wikitext.json` and `--set tokenizer=bpe vocab_size=...`, and took between 45 minutes and two hours on a single CPU core. Their logs are in `checkpoints/example/experiments/`.

A model's loss is measured per token, and a bpe token is several characters long, so the losses of models with different tokenizers can't be compared directly. `val_loss_per_char`, the loss per token divided by the characters per token of the validation text, can: it says how well the model predicts the same text, whatever it is cut into.

### The model and the training run

`ModelConfig` sets the size: `n_layer`, `n_embd` (width), `n_head`, `block_size` (how many tokens of context the model sees) and `dropout`. `TrainingArguments` is the training run: `batch_size`, `max_iters`, `learning_rate`, how often to evaluate (`eval_interval`), and `patience`, which stops the run once the validation loss has not improved for that many evaluations. The version of the model with the lowest validation loss is the one that is kept.

```python
model = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size, n_layer=6, n_embd=384, n_head=6, block_size=256))
args = TrainingArguments(data_path="data/input.txt", out_path="runs/bigger.pt", max_iters=5000, learning_rate=1e-3,
                         min_lr=1e-4, precision="auto")
```

Three sizes that have been tried, each with a config file for the [command line](#the-command-line):

| model | config | made for |
|---|---|---|
| 1.8M parameters: 4 layers, 192-dim, 128 tokens of context | `configs/example/pretrain.json` | a laptop CPU, ~35 minutes |
| 10.8M: 6 layers, 384-dim, 256 tokens | `configs/pretrain_gpu.json` | a GPU |
| 59M: 12 layers, 640-dim, 512 tokens, on a billion characters of TinyStories | `configs/colab/pretrain.json` | a Colab GPU, ~2 hours ([results](docs/colab.md)) |

Training uses the GPU automatically when there is one (`device` defaults to `"auto"`). `precision` sets the number format: `fp32` (the default), `bf16`, `fp16`, or `auto`, which picks bf16 on GPUs that support it natively (A100, L4, RTX 30xx and newer), fp16 with loss scaling on older ones (T4, V100) and fp32 on a CPU. 16-bit training is several times faster on a GPU.

## See the results

While it trains, a run prints its training and validation loss at every evaluation and appends them to the `*.metrics.jsonl` file next to its checkpoint; at the end it prints a sample of what the model writes. `compare` then puts any number of saved models side by side, here the five of the table above:

```python
from charlm import compare, format_table, plot_curves

rows = compare(["runs/shakespeare_char.pt", "runs/shakespeare_bpe512.pt", "runs/shakespeare_bpe1024.pt",
                "checkpoints/example/wikitext.pt", "runs/wikitext_bpe1024.pt"])
print(format_table(rows))
```

```
model                            stage     data           tokenizer  vocab  params  step  val loss  per char
runs/shakespeare_char.pt         pretrain  input.txt      char       100    1.84M   3000  1.476     1.476
runs/shakespeare_bpe512.pt       pretrain  input.txt      bpe        512    2.00M   1500  2.865     1.497
runs/shakespeare_bpe1024.pt      pretrain  input.txt      bpe        1024   2.20M   750   3.534     1.500
checkpoints/example/wikitext.pt  pretrain  wikitext2.txt  char       100    1.84M   4000  1.373     1.373
runs/wikitext_bpe1024.pt         pretrain  wikitext2.txt  bpe        1024   2.20M   4000  3.089     1.237
```

- `val loss` is the loss per token on the model's own validation text, and `per char` the same per character, which is the column to compare models with different tokenizers by.
- `compare(paths, data_paths=[...])` adds a column per text file: each model's loss per character on the held-out end (the last 10%) of that text, whether or not the model was trained on it. This is how to compare models that were trained on different data. `text_loss(model, tokenizer, path)` is that one number.
- `plot_curves(rows, "curves.png")` draws the validation loss curves of the models that were trained on text into one chart.
- For models from the chat stages, the table shows their accuracy on the tasks instead.

A `text-generation` pipeline continues a prompt with any model; `temperature`, `top_k` and `max_new_tokens` control the sampling, and `.stream(...)` prints the text while it is written. For more than the table shows, the `*.metrics.jsonl` files are one JSON object per line, ready for pandas or a spreadsheet.

## Fine-tune a model on new text

Fine-tuning is the same `Trainer`, given a trained model instead of a new one. The model keeps its tokenizer and its size, and a trained model needs far fewer steps than a new one.

**How much does the base model help?** `checkpoints/example/wikitext.pt` is the example model trained on WikiText-2. This fine-tunes it on Tiny Shakespeare for 1,000 steps, about half an hour on one CPU core, and measures it on both texts:

```python
model = Transformer.from_pretrained("checkpoints/example/wikitext.pt")
tokenizer = Tokenizer.from_pretrained("checkpoints/example/wikitext.pt")

args = TrainingArguments(data_path="data/input.txt", out_path="runs/wikitext_shakespeare.pt", max_iters=1000,
                         eval_interval=100, eval_iters=50, learning_rate=1e-3, min_lr=1e-4, warmup_iters=50)
Trainer(model, tokenizer, args).train()

rows = compare(["checkpoints/example/wikitext.pt", "runs/wikitext_shakespeare.pt", "runs/char.pt"],
               data_paths=["data/input.txt", load_dataset("wikitext2")])
print(format_table(rows))
```

The table has that run, the same run with two lower learning rates and with three times the steps, and `runs/char.pt` of the quick start, which was trained on Shakespeare alone. Each loss is per character, on the held-out last 10% of the text. The numbers are from the `finetune` [command](#the-command-line) with these settings (`configs/example/finetune.json`):

| model | steps on Shakespeare | loss on Shakespeare | loss on WikiText-2 |
|---|---|---|---|
| the WikiText-2 model, before fine-tuning | 0 | 2.402 | **1.381** |
| fine-tuned, `learning_rate=1e-4` | 1,000 | 1.549 | 1.764 |
| fine-tuned, `learning_rate=3e-4` (the default) | 1,000 | 1.488 | 1.943 |
| fine-tuned, `learning_rate=1e-3` (the settings above) | 1,000 | 1.466 | 2.308 |
| fine-tuned, `learning_rate=1e-3`, `max_iters=3000` | 3,000 | **1.440** | 2.794 |
| trained on Shakespeare from scratch, `learning_rate=1e-3` | 3,000 | 1.487 | 3.218 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/finetuning_dark.png">
  <img alt="Line chart of validation loss per character on Tiny Shakespeare over training steps. Both fine-tuned runs start from the WikiText-2 model, at 2.41 before any training. The run of 1,000 steps falls to 1.65 within 100 steps and ends at 1.464. The run of 3,000 steps is below the model trained from scratch at every evaluation and ends at 1.428. The model trained from scratch is at 2.02 after 250 steps and 1.62 after 1,000, and its best checkpoint is 1.476 at step 3,000." src="docs/figures/finetuning.png">
</picture>

- **It starts ahead.** The WikiText-2 model has never seen a play, and its loss on Shakespeare is 2.40. But it knows English, and 100 steps bring it to 1.65, where the model trained from scratch only gets between its 750th and 1,000th step.
- **It stays ahead.** After 1,000 steps it is at 1.466, already past the best checkpoint of the model trained from scratch (1.487, at step 3,000). Given the same 3,000 steps it reaches 1.440, and it is ahead at every evaluation on the way. Each of these is a single run.
- **The learning rate decides how much it forgets.** The more the model moves towards Shakespeare, the more WikiText it loses: at `1e-4` its WikiText loss rises from 1.38 to 1.76, at `1e-3` to 2.31, and with three times the steps to 2.79. That is still below the 3.22 of a model that never saw WikiText. The default, `3e-4`, is in between; set it lower to keep more of the base model and higher to fit the new text.
- **It helps most when the new text is small.** With only the first 100,000 characters of Shakespeare, a model trained from scratch starts to memorize them after 500 steps and reaches 2.25 on the held-out Shakespeare. The WikiText-2 model fine-tuned on the same 100,000 characters reaches 1.96 (2.40 before fine-tuning). Here the lower learning rates were the better ones: 1.97 at `1e-4`, 1.96 at `3e-4` and 2.10 at `1e-3`.

The curves in the figure are the losses logged during training, each estimated from 50 random batches of the validation text. The table measures the whole held-out part, so its numbers differ a little. The logs of all of these runs are in `checkpoints/example/experiments/`.

A model with a `byte` or `bpe` tokenizer can be fine-tuned on any text. A `char` model only knows the characters its tokenizer was made for (plus the rest of printable ASCII), and the trainer says so if the new text has others. Either make the tokenizer for both texts from the start (`train_tokenizer("char", files=[first, second])`), or clean the new text to ASCII with `load_dataset("files", ...)`.

## From a base model to a chat model

A base model only continues text. Three more stages make it follow instructions:

- **SFT** (supervised fine-tuning) teaches it a chat format and a set of tasks, such as "Reverse the word: love" → "evol".
- **DPO** (preference tuning) trains it on pairs of a correct answer and one of its own wrong answers.
- **GRPO** (reinforcement learning) lets it sample several answers per prompt and rewards the correct ones.
- With **reasoning**, SFT teaches it to work out math problems step by step, between `<|think|>` and `<|/think|>`, before it answers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/example_models_dark.png">
  <img alt="Diagram of the example models. data/input.txt (Tiny Shakespeare, 1.1M characters) is pretrained into base.pt (writes Shakespeare, val loss 1.48, 0% on the tasks). SFT turns it into sft.pt (82% on 5 tasks, addition 13%), which DPO turns into dpo.pt (82%, addition 20%) and GRPO into grpo.pt (84%, addition 24%). SFT with reasoning turns base.pt into sft_reasoning.pt (99-100% on addition, subtraction, multiplication and division; word problems 22%), which GRPO turns into grpo_reasoning.pt (word problems 34%)." src="docs/figures/example_models.png">
</picture>

Each stage has its own trainer, used like `Trainer`, and its own options: `SFTTrainer` with an `SFTConfig`, `DPOTrainer` with a `DPOConfig`, `GRPOTrainer` with a `GRPOConfig`. The options of the example models are in `configs/example/`, and `load_config` reads such a file into the options object:

```python
from charlm import (GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer, TaskSuite, Tokenizer, Transformer,
                    evaluate_tasks, load_config, pipeline)

model = Transformer.from_pretrained("runs/char.pt")
tokenizer = Tokenizer.from_pretrained("runs/char.pt")

args = load_config(SFTConfig, "configs/example/sft.json")
args.out_path = "runs/sft.pt"
SFTTrainer(model, tokenizer, args).train()  # the base model becomes a chat model

args = load_config(GRPOConfig, "configs/example/grpo.json")
args.out_path = "runs/grpo.pt"
GRPOTrainer(model, tokenizer, args).train()  # and practises addition, with a reward for each right answer

ask = pipeline("chat", model, tokenizer)
print(ask("Reverse the word: prince"))

examples = TaskSuite(open("data/input.txt").read()).eval_set(200)  # 200 held-out prompts per task
print(evaluate_tasks(model, tokenizer, examples))                  # {'acc': ..., 'acc/reverse': ..., 'acc/add': ...}
```

What the example models in `checkpoints/example/` show, each on its own page:

- **[SFT, DPO and GRPO](docs/chat_pipeline.md).** How the three stages work, and what each one adds: on addition, the hard task, 13% of held-out problems are right after SFT, 20% after DPO and 24% after GRPO. All of it trains on a laptop CPU in about 70 minutes.
- **[Reasoning step by step](docs/reasoning.md).** The same 1.8M-parameter base model, fine-tuned two ways, gets 4-31% of held-out additions, subtractions, multiplications and divisions right when it answers directly, and 99-100% when it writes out the steps first.
- **[A bigger model on a GPU](docs/colab.md).** A [Colab notebook](https://colab.research.google.com/github/Lior-Baruch/Char_Transformer_Language_Model/blob/master/notebooks/colab_pipeline.ipynb) pretrains a 59M-parameter model on a billion characters of TinyStories and fine-tunes it to reason.

## The library at a glance

Everything is imported from `charlm`.

| | |
|---|---|
| `train_tokenizer(kind, files=..., vocab_size=...)` | a new `char`, `byte` or `bpe` tokenizer for text files |
| `Transformer(ModelConfig(vocab_size=..., ...))` | a new model |
| `Transformer.from_pretrained(path)`, `Tokenizer.from_pretrained(path)` | a saved model and its tokenizer |
| `model.save_pretrained(path, tokenizer)` | save both in one file |
| `Trainer(model, tokenizer, TrainingArguments(...)).train()` | train on text: pretraining for a new model, fine-tuning for a trained one |
| `SFTTrainer`, `DPOTrainer`, `GRPOTrainer` | the chat stages, with an `SFTConfig`, `DPOConfig` or `GRPOConfig` |
| `pipeline("text-generation", ...)`, `pipeline("chat", ...)` | a model as a function, from a path or from a model and its tokenizer |
| `compare`, `format_table`, `plot_curves`, `text_loss` | the results of saved models |
| `evaluate_tasks(model, tokenizer, examples)` | a chat model's accuracy on task prompts (`TaskSuite` makes them) |
| `load_dataset(name)` | download a corpus; returns the path of its text file |
| `set_seed(seed)` | make the random numbers, and so a new model's weights, repeatable |

- A trainer trains the model it is given in place and saves it to `out_path`. `train()` returns the saved model's metrics, and `on_eval=` takes a function that is called at every evaluation.
- A model is saved as one `.pt` file that holds its weights, its `ModelConfig`, its tokenizer and the options it was trained with.
- `from_pretrained`, the trainers and `pipeline` use a GPU when there is one (`device="auto"`).
- Underneath are plain functions that can be used on their own: `model.generate` (sampling with a KV cache), `tokenizer.encode` and `decode`, `chat` and `sample_replies` (batched replies), `encode_chat_example` (loss masking), `dpo.dpo_loss`, `grpo.grpo_loss`.

## The command line

Every step is also a command that takes its options from a JSON file (`--config`) and `--set key=value` overrides. The commands and the config files in `configs/` are what produced the results in this README and in `docs/`:

```bash
python -m charlm pretrain --config configs/example/pretrain.json --set tokenizer=bpe vocab_size=512 out_path=runs/bpe.pt
python -m charlm finetune --set init_from=runs/bpe.pt data_path=my_text.txt out_path=runs/mine.pt
python -m charlm sft --config configs/example/sft.json --set out_path=runs/sft.pt

python -m charlm generate --model runs/bpe.pt --prompt "ROMEO:" --max-new-tokens 300
python -m charlm chat --model checkpoints/example/sft_reasoning.pt "What is 386 * 7?"
python -m charlm results runs/*.pt --data data/input.txt --plot runs/curves.png
python -m charlm eval --model checkpoints/example/sft.pt checkpoints/example/grpo.pt --show 2
python -m charlm tokenize --model runs/bpe.pt "To be, or not to be: that is the question."
python -m charlm prepare-data wikitext2
```

- `pretrain` builds the tokenizer and the model from its config (`tokenizer`, `vocab_size`, `model.*`); the other training commands (`finetune`, `sft`, `dpo`, `grpo`) load the model named by `init_from`.
- `--print-config` lists every option of a training command with its value, and `python -m charlm <command> --help` describes the others.
- In Python, the commands are the functions `pretrain`, `finetune`, `sft`, `dpo` and `grpo`, each taking the options object that `load_config` reads from a file.

## How it works

### Tokenizers (`charlm/tokenizer.py`)

- **`char`**: each character is one token. The vocabulary is every printable ASCII character and the newline, plus any other character of the training text, so digits and symbols that never appear in Shakespeare can still be used later.
- **`byte`** and **`bpe`**: ids 0-255 are the bytes of UTF-8, and every merge that bpe learns adds one token made of two existing ones. Pairs are only merged inside a word (a word keeps the space before it), so a token never spans two words. To encode a word, the merges are applied in the order they were learned. Training counts each distinct word once, which takes about a second for Tiny Shakespeare.
- Every tokenizer also has four special tokens that mark the parts of a chat (`<|user|>`, `<|assistant|>`, `<|end|>` and padding). A checkpoint stores its tokenizer, so a model always comes with the right one.

### Model (`charlm/model.py`)

A decoder-only transformer:
- Token and position embeddings.
- Pre-norm transformer blocks, each with causal multi-head self-attention and a feed-forward network (ReLU, 4x wide).
- A final LayerNorm and a linear layer that outputs the next-token scores.

Attention is scaled by 1/sqrt(head_size). When generating, a KV cache keeps each layer's keys and values, so each new token costs one position instead of the whole context. The model only ever sees token ids, so nothing in it depends on the tokenizer or the text.

### Pretraining and fine-tuning (`charlm/pretrain.py`)

- Random windows of `block_size` tokens are the training inputs, and the target at every position is the next token.
- The last 10% of each file is held out as validation data. `max_val_chars` caps that part (the Colab config holds out 2M tokens rather than 10% of a billion). ASCII text with a char tokenizer is stored as one byte per token, so a 1 GB corpus fits in 1 GB of memory.
- The learning rate follows a linear warmup, then a cosine decay.
- The checkpoint with the lowest validation loss is kept, and training stops early once the validation loss stops improving.
- Fine-tuning is the same loop, started from a trained model and its tokenizer instead of a new one. Its first evaluation, step 0, is the base model's loss on the new text before any training.

### The chat stages

[docs/chat_pipeline.md](docs/chat_pipeline.md) explains the chat template, the loss masking of SFT, the synthetic tasks and the DPO and GRPO losses, and [docs/reasoning.md](docs/reasoning.md) the reasoning tokens and scratchpads.

## Experiment ideas

- **Tokenizers.** Sweep `vocab_size`, or train a `bpe` model on a bigger corpus, where it has enough text to learn whole words. Compare `byte` with `char` on text with accents or emoji.
- **Data.** Train the same model on two corpora and measure each on the other's text (`compare` with `data_paths`). Or see how the loss falls with more data (`load_dataset` with `max_chars`).
- **Model.** Scale the model or the context (`ModelConfig`) and watch how the loss and the samples change.
- **Fine-tuning.** Fine-tune on less and less text and compare with training from scratch. Sweep `learning_rate` and watch how much of the old text the model forgets (`compare` with both texts as `data_paths`).
- **Reasoning.** Change the scratchpad format in `reasoning.py` (e.g. drop the running answer `A=`, or the carries) and see which parts the model needs. Or train on 2-digit numbers and test on 3-digit ones.
- **SFT.** Train on less data (`n_train`), train on a subset of `tasks` and test on the others, or skip pretraining and see how much the base model helps. Or run the chat stages on a `bpe` base model: can it still reverse a word?
- **DPO.** Sweep `beta` and `nll_coef`. Or build the pairs from a different model than the one being trained (`data_path`), or keep the model close to another one (`ref_model`).
- **GRPO.** Sweep `kl_coef` (try 0), `group_size` and `temperature`, or set `updates_per_batch` > 1 so the clipping matters. Or give addition partial credit per correct digit, or add a task in `tasks.py` with its own reward.

## Project layout

```
charlm/
  tokenizer.py    char, byte and bpe tokenizers, with the chat (and reasoning) special tokens
  model.py        the transformer, sampling with a KV cache, per-token log-probabilities
  trainer.py      Trainer, SFTTrainer, DPOTrainer, GRPOTrainer: train a model object
  pipelines.py    pipeline: a trained model as a function that writes text or answers a message
  pretrain.py     training on text: the options, the training loop, and the pretrain command
  finetune.py     the finetune command: continue training a saved model on new text
  results.py      compare models: the table, the loss on any text, the loss curves
  notebook.py     for Jupyter: a chart that redraws while a model trains, a chart of the next tokens, widgets
  data.py         text files and batches
  datasets.py     downloading and cleaning larger corpora (load_dataset)
  checkpoint.py   save/load a model together with its config and tokenizer
  config.py       dataclass configs from JSON files + key=value overrides
  training.py     shared training utilities (optimizer, LR schedule, precision, resuming, metrics logging)
  chat.py         chat template, loss masking, batched reply sampling
  tasks.py        synthetic instruction tasks with held-out splits and a reward
  reasoning.py    the <|think|> reply format and the step-by-step arithmetic traces
  evaluation.py   task accuracy
  sft.py, dpo.py, grpo.py   the chat stages: their options, training loops and commands
  cli.py          `python -m charlm ...`
configs/
  example/        the example models (CPU): pretrain, finetune, sft, dpo, grpo
  reasoning/      SFT and GRPO with and without reasoning, and the phrasing-split experiment (CPU)
  colab/          the 59M-parameter pipeline (GPU)
checkpoints/example/   trained example models, their metrics and the DPO pairs
  experiments/    metrics of the comparison runs (their models are not in the repository)
docs/
  chat_pipeline.md, reasoning.md, colab.md   the chat stages, explained, with the results of the example models
  figures/        the figures, drawn by the make_*.py scripts next to it
  colab_run/      the training logs of the Colab run
data/input.txt    Tiny Shakespeare (1.1M characters)
notebooks/
  playground.ipynb       train models on your own computer and try them, live
  colab_pipeline.ipynb   the 59M-parameter pipeline on a Colab GPU
tests/            pytest suite, including tiny end-to-end runs of every trainer and command
.github/workflows/   CI: lint and tests on every pull request and push to master; a check that the datasets still download
char_transformer_language_model.ipynb   the original self-contained notebook walkthrough
```

Run the tests with `pip install pytest && pytest tests`. GitHub Actions also runs them, together with the `pyflakes` linter, on every pull request and every push to `master`.

## The original notebook

`char_transformer_language_model.ipynb` builds and trains the pretraining model step by step in a single file, without the library. It is a good place to start reading.

## License

This project is open source and available under the [MIT License](LICENSE).
