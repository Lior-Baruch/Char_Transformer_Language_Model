# Reasoning step by step

[← Back to the README](../README.md)

With `reasoning: true`, [SFT](chat_pipeline.md) teaches the model to work out math problems step by step, between `<|think|>` and `<|/think|>`, before it answers:

```python
from charlm import pipeline

ask = pipeline("chat", "checkpoints/example/sft_reasoning.pt")
ask("What is 386 * 7?")                         # '2702'
ask("What is 386 * 7?", return_reasoning=True)  # ('6*7=42+0=42 A=2, 8*7=56+4=60 A=02, 3*7=21+6=27 A=2702 => 2702', '2702')
ask("Adam has 12 apples to divide equally among 3 friends. How many each?", return_reasoning=True)
# ('12/3: 01/3=0 r1 A=0, 12/3=4 r0 A=04 => 4', '4')
```

To teach this to a model of your own, set `args.reasoning = True` on the `SFTConfig` of an [`SFTTrainer`](chat_pipeline.md#running-it). From the command line, `python -m charlm chat --model checkpoints/example/sft_reasoning.pt "What is 386 * 7?"` prints the reasoning as `[thinking: ...]` before the answer.

**Contents:** [Reasoning tokens](#reasoning-tokens) · [With and without the scratchpad](#with-and-without-the-scratchpad) · [Giving GRPO and DPO something to learn](#giving-grpo-and-dpo-something-to-learn)

## Reasoning tokens

With `reasoning: true`, SFT adds two special tokens, `<|think|>` and `<|/think|>`, and the replies to the math tasks show their work before the answer. The scratchpads work digit by digit, like arithmetic on paper, so each step is small enough for a tiny model to learn:

```
What is 47 + 85?   <|think|>7+5+0=12 A=2, 4+8+1=13 A=132 => 132<|/think|>132
What is 82 - 47?   <|think|>2-7-0=5 b1 A=5, 8-4-1=3 b0 A=35 => 35<|/think|>35
What is 47 * 6?    <|think|>7*6=42+0=42 A=2, 4*6=24+4=28 A=282 => 282<|/think|>282
What is 84 / 6?    <|think|>08/6=1 r2 A=1, 24/6=4 r0 A=14 => 14<|/think|>14
Maya has 12 cookies to divide equally among 3 friends. How many each?
                   <|think|>12/3: 01/3=0 r1 A=0, 12/3=4 r0 A=04 => 4<|/think|>4
```

- Addition and multiplication go from the rightmost digit, writing the carry (`+1`). Subtraction writes the borrow (`b1`). Division goes from the left, writing the remainder (`r2`).
- `A=` is the answer so far. The trace ends with `=> answer`, which the model then copies after `<|/think|>`.
- Word problems first write the equation (`12/3:`), so the model has to work out which operation the story needs.
- Only the final answer is scored. The evaluation also reports `trace/<task>`, the share of replies whose reasoning matches the taught method exactly.

The tokens are appended after the existing ones, so a model without them (like `base.pt`) keeps every token id. The model's embedding grows by two rows (`model.resize_vocab`). DPO builds its chosen replies with the reasoning when the model has these tokens, and GRPO logs `closed_think`, the share of sampled replies that finish their reasoning within `max_new_tokens`. A reply that is cut off has no answer and gets reward 0.

## With and without the scratchpad

Does writing out the steps help a 1.8M-parameter model do arithmetic? To find out, two SFT runs start from the same `base.pt`, with the same 100,000 examples of nine tasks (`reverse`, `uppercase`, `spell`, `length` and the math tasks `add`, `sub`, `mul`, `div`, `word`), the same 5,000 steps and the same batch size. The only difference is the replies to the math tasks: the plain model answers directly, the reasoning model first writes the [scratchpad](#reasoning-tokens). Both then get 300 steps of GRPO on the five math tasks (16 prompts x 8 replies). The plain model is its own run on the nine tasks, not the example `sft.pt` (which trained on five tasks and scores 13% on addition). Accuracy on 500 held-out prompts per task, from these commands:

```bash
python -m charlm sft  --config configs/reasoning/sft_reasoning.json   # ~65 min on 2 CPU cores
python -m charlm grpo --config configs/reasoning/grpo_reasoning.json  # ~13 min
python -m charlm sft  --config configs/reasoning/sft_plain.json       # ~35 min; the plain models are not in the
python -m charlm grpo --config configs/reasoning/grpo_plain.json      # ~5 min   repository, only their metrics
python -m charlm eval --model checkpoints/example/sft_reasoning.pt --n-per-task 500 --max-new-tokens 100 --show 9 \
    --tasks reverse uppercase spell length add sub mul div word
```

Like the example configs, the reasoning configs write to `checkpoints/example/` and replace the models there.

| model | reverse | uppercase | spell | length | add | sub | mul | div | word | overall |
|---|---|---|---|---|---|---|---|---|---|---|
| plain SFT | 99.2% | 100% | 100% | 100% | 8.0% | 4.4% | 30.6% | 20.6% | 4.4% | 51.9% |
| plain SFT + GRPO | 98.8% | 100% | 99.8% | 100% | 10.4% | 5.6% | 31.0% | 24.4% | 3.4% | 52.6% |
| SFT + reasoning (`sft_reasoning.pt`) | 99.2% | 99.4% | 99.4% | 100% | **99.6%** | **100%** | **100%** | 99.0% | 21.6% | 90.9% |
| SFT + reasoning + GRPO (`grpo_reasoning.pt`) | 99.0% | 99.4% | 99.4% | 100% | **99.6%** | **100%** | **100%** | **99.4%** | **33.8%** | **92.3%** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reasoning_final_dark.png">
  <img alt="Grouped bar chart of held-out accuracy of four models on add, sub, mul, div, word and all nine tasks. The plain SFT model scores 4% to 31% on the arithmetic tasks, and GRPO barely changes that. Both reasoning models score 99% to 100%. On word problems the plain models score under 5%, the reasoning model 22% and 34% after GRPO. Overall: 52%, 53%, 91% and 92%." src="figures/reasoning_final.png">
</picture>

**The scratchpad solves the arithmetic.** Without it, SFT gets 8% of held-out additions right, 4% of subtractions, 31% of multiplications and 21% of divisions. With it, 99-100% on all four, with numbers up to 999 (99 for addition, and up to 8991 / 9 for division). The model, the prompts and the number of steps are the same. The model also follows the method exactly: on add, sub, mul and div, 99-100% of its scratchpads are the taught trace, character for character.

Where does the plain model go wrong? It gets the size of the answer right: 91-100% of its answers have the right number of digits, and when an answer has a hundreds digit (a thousands digit for multiplication), that digit is right 89-97% of the time. The lower digits are much worse: an addition's ones digit is right only 9% of the time, about a random guess, even though it depends on nothing but the two ones digits. A subtraction's tens and ones digits are right 20% and 13% of the time. Multiplication is the exception at the end: its ones digit is right almost always, because the last digit of `386 * 7` only depends on `6 * 7`, a times-table fact. Its middle digits are right only half the time. With a scratchpad, each digit gets its own step, computed from the two digits it combines and the carry written just before it: `8*7=56+4=60`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reasoning_digits_dark.png">
  <img alt="Four small grouped bar charts, one per arithmetic task, showing the share of held-out answers with each digit right, by place value. The reasoning model gets every digit right 99-100% of the time. The plain model gets the highest place value right 89-97% of the time, but the ones digit of an addition only 9%, the tens and ones of a subtraction 20% and 13%, the middle digits of a multiplication 54% and 50% (its ones digit 100%), and the tens and ones of a division 33% and 66%." src="figures/reasoning_digits.png">
</picture>

During training, the reasoning model reaches 100% on multiplication first (step 2,000) and on division last (step 4,250), while the plain model stays at or below 28% on every math task.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reasoning_sft_dark.png">
  <img alt="Five small line charts of held-out accuracy during SFT on add, sub, mul, div and word, for the plain and the reasoning model. The reasoning model reaches 100% on mul by step 2,000, on add and sub by step 3,250 and on div by step 4,250. The plain model stays at or below 28%. On word problems the reasoning model stays between 16% and 28% after step 1,000, and the plain one at or below 6%." src="figures/reasoning_sft.png">
</picture>

**The price is length.** A reasoning reply averages 39-73 tokens per math task, against 3-5 for a direct answer, about 15 times longer. Training on the longer replies took almost twice as long on the same hardware (63 minutes instead of 36), and every answer takes that many more steps to generate.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reasoning_cost_dark.png">
  <img alt="Horizontal bar chart of average reply length per math task. Plain SFT replies are 3-5 tokens long and 4-31% right; reasoning replies are 39 tokens for add (100% right), 59 for sub (100%), 66 for mul (100%), 73 for div (99%) and 45 for word problems (22%)." src="figures/reasoning_cost.png">
</picture>

**Word problems are about language, not arithmetic.** The reasoning model gets 22% of the held-out word problems. They are asked in a fourth phrasing it never saw. The same problems asked in one of its three training phrasings get 98%:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reasoning_word_dark.png">
  <img alt="Dot plot of word-problem accuracy per operation. In the phrasings it trained on, the reasoning model gets 100% of addition, subtraction and multiplication stories and 92% of division stories. In the new phrasing it gets 25% of addition (45% after GRPO), 2% of subtraction (1% after GRPO), 1% of multiplication (22% after GRPO) and 60% of division (71% after GRPO)." src="figures/reasoning_word.png">
</picture>

<details>
<summary>The numbers</summary>

| model | phrasing | accuracy | first equation has the right value | + | - | * | / |
|---|---|---|---|---|---|---|---|
| SFT + reasoning | never trained on | 22% | 28% | 25% | 2% | 1% | 60% |
| SFT + reasoning | trained on | 98% | 100% | 100% | 100% | 100% | 92% |
| SFT + reasoning + GRPO | never trained on | 34% | 33% | 45% | 1% | 22% | 71% |
| SFT + reasoning + GRPO | trained on | 97% | 100% | 100% | 100% | 100% | 89% |

The equation column checks the equation the model writes first (like `12/3:`) by its result. A few replies write an equation with the wrong result but still reach the right answer, so accuracy can be slightly higher than that column.

</details>

With the new phrasing, the model mostly writes the wrong equation first. It reads "There are 7 marbles and 8 more arrive" as `87+8`, and "Adam puts 20 stickers into 5 equal groups" as `20+5`. Three phrasings per operation are not enough for a character-level model to learn what the words mean. More phrasings, or a bigger model pretrained on more English (like the [Colab model](colab.md)), are the natural next experiments.

**GRPO has little left to teach, but it helps with the new phrasing.** The reasoning model already gets 99% of its sampled training replies right, so only ~5% of the groups contain both a right and a wrong reply, and only those carry a reward signal (the KL penalty acts on all of them, but it only pulls the model back toward the SFT model). The arithmetic stays at 99-100%. Still, held-out word problems rise from 22% to 34%, although GRPO trains only on the three training phrasings. The gains have different causes. Multiplication stories go from 1% to 22% because the model now reads them right: its first equation is right 22% of the time instead of 1%. Addition stories go from 25% to 45% although the model writes the right equation just as often (50% before, 49% after): it now finishes the sum it wrote more often. The plain model's GRPO run goes nowhere: its reward stays near 20%, and no task's held-out accuracy moves by more than 4 points. GRPO took 5 minutes for the plain model and 13 for the reasoning one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reasoning_grpo_dark.png">
  <img alt="Three line charts over 300 GRPO steps. Reward: the reasoning model gets 98-99% of its sampled replies right throughout, the plain model 16-22%. Groups with both right and wrong replies: 31-40% for the plain model, 3-8% for the reasoning model. Held-out word problems in the new phrasing: the reasoning model rises from 18% to 28% (50 prompts), the plain model stays at 0-4%." src="figures/reasoning_grpo.png">
</picture>

Replies of the plain and the reasoning SFT model to the first held-out prompts of each math task (greedy):

| prompt | expected | plain SFT | SFT + reasoning |
|---|---|---|---|
| What is 65 + 11? | `76` | `78` ✗ | `<\|think\|>5+1+0=06 A=6, 6+1+0=07 A=076 => 76<\|/think\|>76` ✓ |
| What is 83 + 41? | `124` | `127` ✗ | `<\|think\|>3+1+0=04 A=4, 8+4+0=12 A=124 => 124<\|/think\|>124` ✓ |
| What is 324 - 172? | `152` | `177` ✗ | `<\|think\|>4-2-0=2 b0 A=2, 2-7-0=5 b1 A=52, 3-1-1=1 b0 A=152 => 152<\|/think\|>152` ✓ |
| What is 585 - 559? | `26` | `10` ✗ | `<\|think\|>5-9-0=6 b1 A=6, 8-5-1=2 b0 A=26, 5-5-0=0 b0 A=026 => 26<\|/think\|>26` ✓ |
| What is 370 * 2? | `740` | `740` ✓ | `<\|think\|>0*2=00+0=00 A=0, 7*2=14+0=14 A=40, 3*2=06+1=07 A=0740 => 740<\|/think\|>740` ✓ |
| What is 139 * 7? | `973` | `973` ✓ | `<\|think\|>9*7=63+0=63 A=3, 3*7=21+6=27 A=73, 1*7=07+2=09 A=0973 => 973<\|/think\|>973` ✓ |
| What is 468 / 6? | `78` | `81` ✗ | `<\|think\|>04/6=0 r4 A=0, 46/6=7 r4 A=07, 48/6=8 r0 A=078 => 78<\|/think\|>78` ✓ |
| What is 3520 / 8? | `440` | `480` ✗ | `<\|think\|>03/8=0 r3 A=0, 35/8=4 r3 A=04, 32/8=4 r0 A=044, 00/8=0 r0 A=0440 => 440<\|/think\|>440` ✓ |
| Omer puts 12 marbles into 4 equal groups. How many per group? | `3` | `5` ✗ | `<\|think\|>12/4: 01/4=0 r1 A=0, 12/4=3 r0 A=03 => 3<\|/think\|>3` ✓ |
| Lily packs 5 cards into each of 3 boxes. How many cards? | `15` | `25` ✗ | `<\|think\|>55/3: 05/3=1 r0 A=1, 05/3=1 r0 A=11 => 11<\|/think\|>11` ✗ |

The last one shows the word-problem failure: in the unfamiliar phrasing, the model reads "5 cards into each of 3 boxes" as a division, `55/3`.

The plain models are not in the repository, only their metrics (`checkpoints/example/experiments/`); `docs/make_reasoning_figures.py` makes the figures and tables from them.

## Giving GRPO and DPO something to learn

The reasoning model's GRPO runs, above on the CPU and [on Colab](colab.md), had little to learn: the SFT models already got 98-99% of their training problems right. Larger numbers don't help either. The reasoning model never writes more scratchpad steps than it was trained on, so none of 1,440 sampled replies was right when a subtraction or multiplication had a 4-digit number or a division a 4-digit answer, and a group that is all wrong carries no reward signal. A phrasing the model hasn't seen does work. In this experiment SFT trains on word-problem phrasings 0 and 1 only (`"phrasings": [0, 1]`), then GRPO and DPO practise phrasing 2 (`"tasks": ["word"], "phrasings": [2]`), and phrasing 3 stays held out:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reasoning_split_dark.png">
  <img alt="Grouped bar chart for three CPU models on 500 held-out problems per task (the arithmetic bars average add, sub, mul and div). Word problems in phrasing 2, which GRPO and DPO practise: SFT 31%, after GRPO 98%, after DPO 95%. Word problems in phrasing 3, never trained on: SFT 49%, after GRPO 33%, after DPO 23%. Arithmetic: 100%, 100% and 97%." src="figures/reasoning_split.png">
</picture>

- **GRPO learns the new phrasing from rewards alone:** 31% → 98% on held-out numbers, with the arithmetic untouched. Its reward rose from 80% (averaged over the first 25 steps) to 98% by step 50.
- **The phrasing nothing trained on gets worse:** 49% → 33%. GRPO gets better at what it practises, not at reading wording in general. (The first reasoning model's GRPO run improved the held-out phrasing instead, 22% → 34%; it started from SFT on all three training phrasings and practised all five math tasks, so the two runs don't show which outcome is typical.)
- **DPO also learns phrasing 2** (95%), but costs some arithmetic (addition 100% → 92%, division 99% → 94%) and more of phrasing 3 (23%).

`configs/reasoning/phrasing_split/` reproduces the experiment (its models are not in the repository, only their metrics), and `--phrasing` asks the held-out word problems in a given phrasing, e.g. `python -m charlm eval --model checkpoints/example/sft_reasoning.pt --tasks word --phrasing 2`. The Colab configs now use the same split.
