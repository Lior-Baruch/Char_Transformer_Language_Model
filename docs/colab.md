# A bigger model on a GPU (Colab)

[← Back to the README](../README.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lior-Baruch/Char_Transformer_Language_Model/blob/master/notebooks/colab_pipeline.ipynb)

`notebooks/colab_pipeline.ipynb` runs the [chat pipeline](chat_pipeline.md) with [reasoning](reasoning.md) on a Colab GPU with the configs in `configs/colab/`. "Run all" trains every stage; `TRAIN_GRPO` and `TRAIN_DPO` in the first cell switch those two off.

| stage | what it does | time in one run |
|---|---|---|
| data | download TinyStories and keep the first billion characters | 3 min |
| pretrain | 59M parameters (12 layers, 640-dim, 10 heads, 512-character context), 60,000 steps of 64 x 512 characters | 1 h 52 min |
| SFT | all nine checkable tasks with reasoning; word problems in phrasings 0 and 1 | 5 min (early stopping) |
| GRPO | word problems in phrasing 2, which SFT never saw: 32 prompts x 16 replies per step, 150 steps | ~10-15 min (estimate) |
| DPO | the same problems, from pairs of the correct reasoning and the model's own wrong replies, 150 steps | ~10-15 min (estimate) |

GRPO and DPO each start from the SFT model; they are two alternative ways to improve it. They were changed after the run below, so their times are estimates. An L4 is roughly three times slower, so the notebook has a `MAX_ITERS` setting to shorten pretraining. Training runs in bf16 (`"precision": "auto"`). Data and checkpoints are kept on Google Drive. If Colab disconnects, run all the cells again: finished stages are skipped and the interrupted one resumes from its last saved state.

## Results of a Colab run

**Pretraining** ran all 60,000 steps in 1 h 52 min. The validation loss fell to 0.348 nats per character and was still falling at the end, so a longer run would help. Training and validation loss stay together: unlike Tiny Shakespeare, a billion characters is too much to memorize.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/colab_pretraining_dark.png">
  <img alt="Line chart of training and validation loss over 60,000 pretraining steps of the 59M model. Both fall from 0.76 at step 1,000 to about 0.35 at step 60,000 and stay close together; the final validation loss is 0.348." src="figures/colab_pretraining.png">
</picture>

**Fine-tuning** used the configs of the time: SFT on all three training phrasings, then GRPO for 500 steps and DPO for 1,000 steps on all five math tasks. Accuracy on 100 held-out prompts per task:

| model | reverse | uppercase | spell | length | add | sub | mul | div | word | overall |
|---|---|---|---|---|---|---|---|---|---|---|
| SFT with reasoning (step 3,500, kept) | 98% | 99% | 99% | 100% | 99% | 97% | 97% | 99% | **48%** | **92.9%** |
| + GRPO | 95% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 22% | 90.8% |
| + DPO | 93% | 100% | 98% | 100% | 88% | 90% | 80% | 77% | 31% | 84.1% |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/colab_finetuning_dark.png">
  <img alt="Three line charts of held-out accuracy during fine-tuning of the 59M model. SFT: arithmetic rises to 98-100% and word problems in the never-trained phrasing to about 48%; the checkpoint from step 3,500 is kept. GRPO: arithmetic stays at 98-100%, word problems fall from 50% to 23% between steps 100 and 150 and stay there. DPO: arithmetic falls from 98% to 84% and word problems from 48% to 31% over 1,000 steps." src="figures/colab_finetuning.png">
</picture>

- **SFT works.** Besides 97-99% on arithmetic, it gets 48% of the word problems in the phrasing it never saw, against 22% for the 1.8M-parameter CPU model (measured on 100 and 500 prompts). A model pretrained on a billion characters of English reads unfamiliar wording better.
- **GRPO made it worse.** It brought arithmetic to 100%, but word problems in the never-trained phrasing fell from 50% to 23% between steps 100 and 150 and stayed there. The model already got 99% of its sampled training replies right, so only 1-6% of the groups carried a reward signal: there was almost nothing to learn, and nothing kept the unfamiliar phrasing in place.
- **DPO made it worse too:** division 99% → 77%, multiplication 97% → 80%, word problems 48% → 31%, although its training metrics looked healthy (it told chosen from rejected replies apart perfectly). A wrong reply differs from the right one in a digit or two of a ~55-token scratchpad, so pushing it down also pushes down the steps they share; and an accurate model makes few mistakes to pair, so the same pairs were probably seen many times.

After this run, the configs were changed to give GRPO and DPO problems the model actually gets wrong, and to run them for 150 steps instead of 500 and 1,000 (see [Giving GRPO and DPO something to learn](reasoning.md#giving-grpo-and-dpo-something-to-learn)). The new configs haven't been run on a GPU yet. To run them on a Drive that holds an earlier run, first delete `sft.*`, `grpo.*` and `dpo.*` in `MyDrive/charlm/checkpoints` (keep `base.*`); otherwise SFT stops with "finished by a run with different settings". The logs of this run are in `docs/colab_run/`, and `docs/make_colab_figures.py` draws the figures.
