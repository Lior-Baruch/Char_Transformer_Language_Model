"""charlm: a small GPT-style transformer library. Pretrain a model on any text with a char, byte or bpe tokenizer,
fine-tune it on new text, compare the results, and experiment with the rest of the LLM training pipeline:
supervised fine-tuning (SFT) -> preference tuning (DPO) or reinforcement learning (GRPO).

    tokenizer = train_tokenizer('bpe', files='data/input.txt')
    model = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size))
    Trainer(model, tokenizer, TrainingArguments(data_path='data/input.txt', out_path='base.pt')).train()
    print(pipeline('text-generation', 'base.pt')('ROMEO:'))
"""
from .chat import chat, encode_chat_example, format_prompt, sample_replies
from .checkpoint import load_checkpoint, save_checkpoint
from .config import load_config
from .datasets import load_dataset
from .dpo import DPOConfig, dpo
from .evaluation import evaluate_tasks
from .finetune import FinetuneConfig, finetune
from .grpo import GRPOConfig, grpo
from .model import CharTransformerLanguageModel, ModelConfig, Transformer
from .pipelines import pipeline
from .pretrain import PretrainConfig, TrainingArguments, pretrain
from .reasoning import answer_of, format_response, split_reply
from .results import compare, format_table, plot_curves, text_loss
from .sft import SFTConfig, sft
from .tasks import (ALL_TASKS, CHECKABLE_TASKS, MATH_TASKS, TASKS, VERIFIABLE_TASKS, Example, TaskSuite,
                    score)
from .tokenizer import REASONING_TOKENS, BPETokenizer, CharTokenizer, Tokenizer, train_tokenizer
from .trainer import DPOTrainer, GRPOTrainer, SFTTrainer, Trainer
from .training import set_seed

__all__ = [
    # the library: build or load a model and its tokenizer, train them, use them
    'Transformer', 'ModelConfig', 'Tokenizer', 'train_tokenizer', 'load_dataset', 'set_seed',
    'Trainer', 'TrainingArguments', 'SFTTrainer', 'SFTConfig', 'DPOTrainer', 'DPOConfig', 'GRPOTrainer', 'GRPOConfig',
    'pipeline', 'compare', 'format_table', 'plot_curves', 'text_loss', 'evaluate_tasks',
    # the commands as functions: each runs one stage from a config (python -m charlm <stage> --config ...)
    'load_config', 'PretrainConfig', 'pretrain', 'FinetuneConfig', 'finetune', 'sft', 'dpo', 'grpo',
    # the pieces underneath
    'CharTransformerLanguageModel', 'CharTokenizer', 'BPETokenizer', 'REASONING_TOKENS',
    'save_checkpoint', 'load_checkpoint',
    'chat', 'sample_replies', 'format_prompt', 'encode_chat_example',
    'format_response', 'split_reply', 'answer_of',
    'TaskSuite', 'Example', 'score', 'ALL_TASKS', 'VERIFIABLE_TASKS', 'CHECKABLE_TASKS', 'MATH_TASKS', 'TASKS',
]
