# From a base model to a chat model: SFT, DPO and GRPO

[← Back to the README](../README.md)

A base model only continues text. Three more stages turn it into a model that follows instructions, and then improve it:

1. **Supervised fine-tuning (SFT).** The base model learns a chat format and a set of instruction-following tasks, such as "Reverse the word: love" → "evol".
2. **Preference tuning (DPO).** The instruct model is trained on pairs of a correct answer and one of its own wrong answers.
3. **Reinforcement learning (GRPO).** The instruct model samples several answers per prompt and is rewarded for the correct ones.

With `reasoning: true`, SFT also teaches the model to work out math problems step by step before it answers: see [Reasoning step by step](reasoning.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/example_models_dark.png">
  <img alt="Diagram of the example models. data/input.txt (Tiny Shakespeare, 1.1M characters) is pretrained into base.pt (writes Shakespeare, val loss 1.48, 0% on the tasks). SFT turns it into sft.pt (82% on 5 tasks, addition 13%), which DPO turns into dpo.pt (82%, addition 20%) and GRPO into grpo.pt (84%, addition 24%). SFT with reasoning turns base.pt into sft_reasoning.pt (99-100% on addition, subtraction, multiplication and division; word problems 22%), which GRPO turns into grpo_reasoning.pt (word problems 34%)." src="figures/example_models.png">
</picture>

**Contents:** [Running it](#running-it) · [How it works](#how-it-works) · [Results of the example models](#results-of-the-example-models)

## Running it

Chat with the example models, or measure them on held-out prompts:

```python
from charlm import TaskSuite, Tokenizer, Transformer, evaluate_tasks, pipeline

ask = pipeline("chat", "checkpoints/example/grpo.pt")
print(ask("Reverse the word: prince"))  # ecnirp

model = Transformer.from_pretrained("checkpoints/example/grpo.pt")
tokenizer = Tokenizer.from_pretrained("checkpoints/example/grpo.pt")
examples = TaskSuite(open("data/input.txt").read()).eval_set(200)  # 200 held-out prompts per task
print(evaluate_tasks(model, tokenizer, examples))                  # {'acc': ..., 'acc/reverse': ..., 'acc/add': ...}
```

Train the stages yourself. Each has a trainer and an options class, and `load_config` reads the options of the example models from `configs/example/`. SFT starts from the base model, and DPO and GRPO each start from the SFT model (two alternative ways to improve it):

```python
from charlm import (DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer,
                    Tokenizer, Transformer, load_config)

model = Transformer.from_pretrained("checkpoints/example/base.pt")
tokenizer = Tokenizer.from_pretrained("checkpoints/example/base.pt")
args = load_config(SFTConfig, "configs/example/sft.json")
args.out_path = "runs/sft.pt"
SFTTrainer(model, tokenizer, args).train()

model = Transformer.from_pretrained("runs/sft.pt")  # the tokenizer stays the same
args = load_config(DPOConfig, "configs/example/dpo.json")
args.out_path = "runs/dpo.pt"
DPOTrainer(model, tokenizer, args).train()

model = Transformer.from_pretrained("runs/sft.pt")
args = load_config(GRPOConfig, "configs/example/grpo.json")
args.out_path = "runs/grpo.pt"
GRPOTrainer(model, tokenizer, args).train()
```

A trainer trains the model it is given, so the `init_from` line of these config files is not used here. Every other option is a field of `args`: `args.kl_coef = 0` or `args.group_size = 16` before `train()` makes a quick experiment.

### The same from the command line

The example models and every number on this page were produced with the commands, which read the same config files:

```bash
python -m charlm chat --model checkpoints/example/grpo.pt "Reverse the word: prince"
python -m charlm chat --model checkpoints/example/sft.pt          # interactive
python -m charlm eval --model checkpoints/example/sft.pt checkpoints/example/dpo.pt checkpoints/example/grpo.pt --show 2
```

```bash
python -m charlm pretrain --config configs/example/pretrain.json   # ~35 min on 4 CPU cores
python -m charlm sft      --config configs/example/sft.json
python -m charlm dpo      --config configs/example/dpo.json
python -m charlm grpo     --config configs/example/grpo.json
```

These configs write to `checkpoints/example/`, so they replace the models that come with the repository (`git checkout checkpoints/example` restores them). To keep those, give each stage its own output file and point the next stages at it:

```bash
python -m charlm pretrain --config configs/example/pretrain.json --set out_path=runs/base.pt
python -m charlm sft      --config configs/example/sft.json  --set init_from=runs/base.pt out_path=runs/sft.pt
python -m charlm dpo      --config configs/example/dpo.json  --set init_from=runs/sft.pt out_path=runs/dpo.pt
python -m charlm grpo     --config configs/example/grpo.json --set init_from=runs/sft.pt out_path=runs/grpo.pt
```

Any config option can be overridden from the command line:

```bash
python -m charlm grpo --config configs/example/grpo.json --set kl_coef=0 group_size=16 out_path=runs/grpo_nokl.pt
```

The stages work on a base model with any tokenizer (`char`, `byte` or `bpe`). The example models use the character tokenizer, which suits these tasks: reversing or spelling a word is a matter of characters.

## How it works

### Chat template

The tokenizer has four special tokens (six with the [reasoning tokens](reasoning.md#reasoning-tokens)). A conversation turn looks like this:

```
<|user|>Reverse the word: love<|assistant|>evol<|end|>
```

### Supervised fine-tuning (`charlm/sft.py`)

- The model is trained on (prompt, response) pairs in the chat template.
- The loss is computed only on the response and `<|end|>` tokens. The prompt positions get target `-100`, so the model learns to answer rather than to imitate the user.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/sft_tokens_dark.png">
  <img alt="Diagram of one SFT example as a row of tokens. The prompt, <|user|>What is 47 + 85?<|assistant|>, is gray: no loss. The reply is colored: the reasoning <|think|>7+5+0=12 A=2, 4+8+1=13 A=132 => 132<|/think|> in orange and the answer 132<|end|> in blue. The model is trained to predict every reply token." src="figures/sft_tokens.png">
</picture>

- The data is synthetic by default (see Tasks below). You can pass your own JSONL file of `{"prompt": ..., "response": ...}` rows with `data_path`.

### Tasks (`charlm/tasks.py`)

The instruction data is generated from the corpus. Every task except `speak` has one correct answer, so a reply can be checked automatically:

| task | example prompt | answer |
|---|---|---|
| reverse | `Reverse the word: love` | `evol` |
| uppercase | `Write in capital letters: love` | `LOVE` |
| spell | `Spell out: love` | `l-o-v-e` |
| length | `How many letters are in "love"?` | `4` |
| add | `What is 38 + 45?` | `83` |
| sub | `What is 704 - 358?` | `346` |
| mul | `What is 386 * 7?` | `2702` |
| div | `What is 912 / 8?` | `114` |
| word | `Adam has 12 apples to divide equally among 3 friends. How many each?` | `4` |
| speak | `Say a line as ROMEO.` | a line ROMEO speaks in the play (SFT only, not checkable) |

Because the answers can be checked, the same tasks give labeled data for SFT, correct/wrong pairs for DPO and a reward for GRPO.

The first five tasks are the defaults. `sub`, `mul`, `div` and `word` are used when a config lists them in `tasks`. Words are 3 to 12 letters long and `add` uses numbers up to 99. `sub` uses numbers up to 999 (never below zero), `mul` multiplies a number up to 999 by one digit, and `div` divides by one digit with no remainder. Word problems use one operation on small numbers, in four phrasings per operation, numbered 0-3. Phrasing 3 is only used for evaluation; a config's `phrasings` option picks which of 0-2 a stage trains on (all three by default), and `eval --phrasing N` asks the held-out problems in phrasing N.

20% of the words, number problems and speeches are held out, and so is one phrasing of each word problem. All accuracy numbers are measured on those held-out prompts, so they show whether the model learned the task rather than memorized the training examples (or, for word problems, the phrasing).

### DPO (`charlm/dpo.py`)

[Direct Preference Optimization](https://arxiv.org/abs/2305.18290) trains on (prompt, chosen, rejected) triples. The loss is:

```
loss = -log sigmoid(beta * ((log π(chosen) - log π_ref(chosen)) - (log π(rejected) - log π_ref(rejected))))
```

- It raises the probability of the chosen reply and lowers the rejected one, relative to a frozen reference model (the SFT model).
- `beta` limits how far the model can move away from the reference.
- By default the pairs come from the model's own mistakes. The SFT model samples several replies per training prompt; for each prompt it got wrong at least once, the correct answer becomes "chosen" and a wrong reply becomes "rejected".
- The pairs are saved to `*.pairs.jsonl`. You can also supply your own pairs with `data_path`.
- `nll_coef` adds the ordinary next-token loss on the chosen reply. When chosen and rejected replies are nearly identical, plain DPO can lower the probability of both; this term keeps the chosen reply likely (see [the DPO results](#dpo)).

### GRPO (`charlm/grpo.py`)

[Group Relative Policy Optimization](https://arxiv.org/abs/2402.03300) is reinforcement learning with a verifiable reward and no value network. Each step works like this:

1. Sample `batch_size` training prompts from `tasks` and `group_size` replies to each, at temperature 1.
2. Reward each reply: 1 if it is correct, 0 if not.
3. Compute each reply's advantage relative to its own group: `(reward - group mean) / group std`. If a group's replies are all right or all wrong, their advantages are all 0: they carry no reward signal, and only the KL penalty below acts on them.
4. Update the model with the PPO clipped objective on the reply tokens, plus a KL penalty (k3 estimator) that keeps it close to the reference model:

```
loss = -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A) + kl_coef * KL(π || π_ref)
```

## Results of the example models

The four main models have 1.84M parameters (192-dim embeddings, 4 layers, 4 heads, 128-character context). They were trained on 4 CPU cores in about 70 minutes: pretraining 33 min, SFT 15, DPO 10, GRPO 11. Accuracy on 500 held-out prompts per task:

```bash
python -m charlm eval --model checkpoints/example/base.pt checkpoints/example/sft.pt checkpoints/example/dpo.pt checkpoints/example/grpo.pt --n-per-task 500
```

| model | reverse | uppercase | spell | length | add | overall |
|---|---|---|---|---|---|---|
| `base.pt` | 0% | 0% | 0% | 0% | 0% | 0% |
| `sft.pt` | 99.0% | 100% | 98.4% | 100% | 13.2% | 82.1% |
| `dpo.pt` | 95.8% | 97.8% | 97.6% | 100% | 20.2% | 82.3% |
| `grpo.pt` | 98.8% | 100% | 98.2% | 100% | **24.2%** | **84.2%** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/final_comparison_dark.png">
  <img alt="Grouped bar chart of held-out accuracy per task for the SFT, DPO and GRPO models. All three are near 100% on reverse, uppercase, spell and length. On addition SFT scores 13%, DPO 20% and GRPO 24%." src="figures/final_comparison.png">
</picture>

The accuracy curves below (SFT, DPO and GRPO) are measured during training on 100 held-out prompts per task (50 for SFT), so they are noisier than the 500-prompt table. The figures are drawn by `docs/make_figures.py`, `docs/make_reasoning_figures.py` and `docs/make_diagrams.py`, and the example tables printed by `docs/make_examples.py`, from the files in `checkpoints/example/` (the Colab figures by `docs/make_colab_figures.py`, from `docs/colab_run/`; `pip install matplotlib`, then e.g. `python docs/make_figures.py`).

### Pretraining

The base model reaches val loss 1.477, the same as the original 10.8M-parameter notebook model (1.478) with a sixth of the parameters. Validation loss stopped improving after step 3,000 while training loss kept falling (the model starts to memorize the training text), so early stopping ended the run at step 3,750 and kept the best checkpoint, from step 3,000.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pretraining_loss_dark.png">
  <img alt="Line chart of training and validation loss over 3,750 pretraining steps. Both fall quickly at first; validation loss flattens around 1.48, reaching its best, 1.477, at step 3,000, while training loss keeps falling to 1.16." src="figures/pretraining_loss.png">
</picture>

It writes Shakespeare and ignores instructions. Given "ROMEO:" it continues with a scene:

```
ROMEO:
Still to us.

First Musician:
Ay, as I had not seen to-morrow?

ANGELO:
Beseech you, be not a love.
```

Asked "Reverse the word: toy", it just keeps writing a play (" the common of the strength…"). That's why it scores 0% on every task.

### SFT

SFT teaches the chat format and the word tasks: they reach 84-100% accuracy by step 1,000 and 98-100% by step 2,000. "Reverse the word: shakespeare" → "eraepsekahs". Its replies to "Say a line as …" sound Shakespearean, if not very meaningful (examples below).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/sft_accuracy_dark.png">
  <img alt="Five small line charts of held-out accuracy during SFT, one per task. Reverse, uppercase, spell and length reach 84-100% by step 1,000 and 98-100% by step 2,000; addition stays between 0% and 16%." src="figures/sft_accuracy.png">
</picture>

Addition is the hard task. The model gets the size of the answer right (first digit 92%, number of digits 98%), but its last digit is close to a random guess, so only 13% of its answers are exact. That leaves room for the next two stages.

### DPO

DPO raises addition from 13% to 20%, at a small cost on reverse and uppercase. This takes `nll_coef=1`. Plain DPO (`nll_coef=0`) made the model worse: overall 82% → 60%, addition 13% → 2%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dpo_comparison_dark.png">
  <img alt="Two line charts over 500 DPO steps. Overall accuracy: DPO with NLL stays at 82-84% while plain DPO falls to 60%. Addition accuracy: DPO with NLL rises from 9% to 25% while plain DPO falls to 2%." src="figures/dpo_comparison.png">
</picture>

The reason is in the pairs. They come from the SFT model's own mistakes, and for addition the correct and wrong answers differ by a digit or two:

| prompt | chosen (correct answer) | rejected (the SFT model's own sampled answer) |
|---|---|---|
| What is 98 + 38? | `136` | `132` |
| What is 15 + 60? | `75` | `74` |
| What is 31 + 96? | `127` | `120` |
| Spell out: universal | `u-n-i-v-e-r-s-a-l` | `u-n-i-v-e-r-s-Al-l` |
| Spell out: beam | `b-e-a-m` | `b-e-n-m` |
| How many letters are in "courtship"? | `9` | `2` |

Plain DPO then pushes down the probability of both the chosen and the rejected answer. Adding the next-token loss on the chosen answer, as in [RPO](https://arxiv.org/abs/2404.19733), prevents that. You can see it in `dpo.metrics.jsonl`: `train_chosen_reward` rises while `train_rejected_reward` falls. All 4,000 pairs are in `checkpoints/example/dpo.pairs.jsonl`.

### GRPO

GRPO raises addition from 13% to 24% without hurting the other tasks. Over training, the reward on sampled replies doubles (8% → 17%).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/grpo_comparison_dark.png">
  <img alt="Two line charts comparing three GRPO runs. Addition accuracy: the final run (addition only, lr 1e-4, KL 0.04) rises from 9% to 23% over 600 steps; training on all tasks stays near 11%; the lr 3e-4 run drops to 4% and was stopped. KL from the SFT model: the lr 3e-4 run jumps to 0.82 within 150 steps, the final run stays between 0.06 and 0.3, the all-tasks run stays near 0.01." src="figures/grpo_comparison.png">
</picture>

Three choices mattered:
- **It trains on addition only** (`"tasks": ["add"]`). The word tasks are already solved, so every reply in their groups gets the same reward, and the only thing that acts on them is the KL penalty. Trained on all tasks, only ~10% of groups had any reward signal, and addition didn't move (13.0%).
- **Groups of 16 replies.** With this group size, ~70% of addition groups contain both right and wrong answers.
- **A gentle update.** A higher learning rate (3e-4) with a weaker KL penalty (0.01) was unstable: the KL to the reference jumped past 0.8 and the reward fell.

The logs of the two runs that didn't work are in `checkpoints/example/experiments/`.

<details>
<summary>What the GRPO training log looks like</summary>

```
device cpu | 16 prompts x 16 replies per step | 500 eval prompts
step 0 | acc 0.816 | acc/reverse 1 | acc/uppercase 1 | acc/spell 0.99 | acc/length 1 | acc/add 0.09 | 3s
step 25 | reward 0.07969 | kl 0.0637 | loss 0.002548 | reply_len 3.484 | groups_with_signal 0.63 | acc 0.824 | acc/reverse 1 | acc/uppercase 1 | acc/spell 0.99 | acc/length 1 | acc/add 0.13 | 32s
step 300 | reward 0.1064 | kl 0.1257 | loss 0.005026 | reply_len 3.505 | groups_with_signal 0.675 | acc 0.822 | acc/reverse 0.99 | acc/uppercase 0.99 | acc/spell 0.98 | acc/length 1 | acc/add 0.15 | 315s
step 600 | reward 0.1698 | kl 0.2222 | loss 0.008886 | reply_len 3.483 | groups_with_signal 0.7475 | acc 0.836 | acc/reverse 0.99 | acc/uppercase 0.99 | acc/spell 0.97 | acc/length 1 | acc/add 0.23 | 628s
saved model to checkpoints/example/grpo.pt
```

- `reward`: the share of sampled replies that were correct in this step's groups.
- `kl`: how far the model has moved from the SFT model, per token.
- `groups_with_signal`: the share of groups with both right and wrong replies. Only those have a reward signal; the KL penalty acts on every group, but it only pulls the model back toward the SFT model.
- `acc/...`: greedy accuracy on held-out prompts, measured every 25 steps.

</details>

### Example replies

These are the first prompts of each task in the 500-per-task evaluation set above, not hand-picked, answered greedily by each model:

| prompt | expected | SFT | DPO | GRPO |
|---|---|---|---|---|
| Reverse the word: toy | `yot` | `yot` ✓ | `yot` ✓ | `yot` ✓ |
| Reverse the word: faster | `retsaf` | `retsaf` ✓ | `retsaf` ✓ | `retsaf` ✓ |
| Write in capital letters: oppression | `OPPRESSION` | `OPPRESSION` ✓ | `OPPRESSION` ✓ | `OPPRESSION` ✓ |
| Spell out: pipes | `p-i-p-e-s` | `p-i-p-e-s` ✓ | `p-i-p-e-s` ✓ | `p-i-p-e-s` ✓ |
| Spell out: meteors | `m-e-t-e-o-r-s` | `m-e-t-e-o-r-s` ✓ | `m-e-t-e-o-r-s` ✓ | `m-e-t-e-o-r-s` ✓ |
| How many letters are in "conqueror"? | `9` | `9` ✓ | `9` ✓ | `9` ✓ |
| What is 65 + 11? | `76` | `72` ✗ | `77` ✗ | `77` ✗ |
| What is 32 + 95? | `127` | `122` ✗ | `127` ✓ | `122` ✗ |
| What is 27 + 41? | `68` | `66` ✗ | `67` ✗ | `61` ✗ |
| What is 33 + 96? | `129` | `122` ✗ | `126` ✗ | `122` ✗ |
| What is 53 + 19? | `72` | `72` ✓ | `70` ✗ | `72` ✓ |

The word tasks are easy for all three. On addition, every wrong answer here has the right leading digits and a wrong last digit, as described under SFT. Each model gets one of these five right; five prompts are too few to show the differences in the table above.

The "Say a line as …" task has no single right answer, so DPO and GRPO don't train on it. SFT and GRPO replies:

| prompt | SFT | GRPO |
|---|---|---|
| Say a line as ROMEO. | I would I have something the countest of him. | I would I have so. |
| Say a line as JULIET. | I would not her had something the city of him. | I would you have some to have some offer'd |
| Say a line as KING RICHARD III. | What is the country the countest? | Then I say, and so shall I stay. |
| Say a line as Nurse. | I would I have so so. | I would I have so. |

GRPO gives the same line for two different speakers.
