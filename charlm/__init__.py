"""charlm: a small GPT-style transformer library. Pretrain a model on any text with a char, byte or bpe tokenizer,
fine-tune it on new text, compare the results, and experiment with the rest of the LLM training pipeline:
supervised fine-tuning (SFT) -> preference tuning (DPO) or reinforcement learning (GRPO)."""
from .chat import chat, encode_chat_example, format_prompt, sample_replies
from .checkpoint import load_checkpoint, save_checkpoint
from .config import load_config
from .datasets import prepare
from .dpo import DPOConfig, dpo
from .evaluation import evaluate_tasks
from .finetune import FinetuneConfig, finetune
from .grpo import GRPOConfig, grpo
from .model import CharTransformerLanguageModel, ModelConfig, Transformer
from .pretrain import PretrainConfig, pretrain
from .reasoning import answer_of, format_response, split_reply
from .sft import SFTConfig, sft
from .tasks import (ALL_TASKS, CHECKABLE_TASKS, MATH_TASKS, TASKS, VERIFIABLE_TASKS, Example, TaskSuite,
                    score)
from .tokenizer import REASONING_TOKENS, BPETokenizer, CharTokenizer, train_tokenizer

__all__ = [
    'Transformer', 'CharTransformerLanguageModel', 'ModelConfig',
    'CharTokenizer', 'BPETokenizer', 'train_tokenizer', 'REASONING_TOKENS',
    'save_checkpoint', 'load_checkpoint', 'load_config', 'prepare',
    'PretrainConfig', 'pretrain', 'FinetuneConfig', 'finetune',
    'SFTConfig', 'sft', 'DPOConfig', 'dpo', 'GRPOConfig', 'grpo',
    'chat', 'sample_replies', 'format_prompt', 'encode_chat_example',
    'format_response', 'split_reply', 'answer_of',
    'TaskSuite', 'Example', 'score', 'ALL_TASKS', 'VERIFIABLE_TASKS', 'CHECKABLE_TASKS', 'MATH_TASKS', 'TASKS',
    'evaluate_tasks',
]
