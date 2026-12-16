"""Using a trained model, in the style of Hugging Face's pipeline:

    generate = pipeline('text-generation', 'checkpoints/base.pt')
    print(generate('ROMEO:', max_new_tokens=300))
    generate.stream('ROMEO:')  # prints the text while the model writes it

    ask = pipeline('chat', 'checkpoints/sft.pt')
    print(ask('What is 386 * 7?'))
"""
import os
import time

import torch

from .chat import chat
from .checkpoint import load_checkpoint
from .training import resolve_device


class TextGenerationPipeline:
    """ continues a prompt. temperature 0 always takes the likeliest token and higher values vary the text more;
    top_k samples from the k likeliest tokens only """

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer

    def __call__(self, prompt='\n', max_new_tokens=300, temperature=0.8, top_k=None, on_token=None):
        """ the prompt and what the model writes after it, as text """
        idx = torch.tensor([self.tokenizer.encode(prompt or '\n')], device=self.model.device)
        out = self.model.generate(idx, max_new_tokens, temperature, top_k, on_token=on_token)
        return self.tokenizer.decode(out[0].tolist())

    def stream(self, prompt='\n', max_new_tokens=300, temperature=0.8, top_k=None):
        """ print the prompt and what the model writes after it, token by token while it is being written """
        shown, flushed = '', time.time()

        def show(idx):
            nonlocal shown, flushed
            text = self.tokenizer.decode(idx[0].tolist())
            if text.endswith('\ufffd'):  # a byte or bpe token can be part of a character: wait for the rest of it
                return
            due = time.time() - flushed > 0.03  # a fast model writes more tokens than a notebook can show one by one
            print(text[len(shown):], end='', flush=due)
            shown, flushed = text, time.time() if due else flushed

        text = self(prompt, max_new_tokens, temperature, top_k, on_token=show)
        print(text[len(shown):], flush=True)


class ChatPipeline:
    """ answers a message; for a model that was taught to chat (SFT) """

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer

    def __call__(self, message, max_new_tokens=128, temperature=0.0, top_k=None, return_reasoning=False):
        """ the model's answer (greedy by default). With return_reasoning, (reasoning, answer): what it wrote
        between <|think|> and <|/think|> before answering, '' if it didn't reason """
        return chat(self.model, self.tokenizer, message, max_new_tokens, temperature, top_k, return_reasoning)


TASKS = {'text-generation': TextGenerationPipeline, 'chat': ChatPipeline}


def pipeline(task, model, tokenizer=None, device='auto'):
    """ a function that runs a model: 'text-generation' continues a prompt, 'chat' answers a message.
    model is the path of a saved model, or a model object given together with its tokenizer """
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {', '.join(TASKS)}")
    if isinstance(model, (str, os.PathLike)):
        model, tokenizer, _ = load_checkpoint(model, resolve_device(device))
    elif tokenizer is None:
        raise ValueError("a model object needs its tokenizer: pipeline(task, model, tokenizer)")
    return TASKS[task](model, tokenizer)
