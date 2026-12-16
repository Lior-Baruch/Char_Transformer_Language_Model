"""Training a model object, in the style of Hugging Face's Trainer:

    tokenizer = train_tokenizer('bpe', files='data/input.txt', vocab_size=1024)
    model = Transformer(ModelConfig(vocab_size=tokenizer.vocab_size))
    Trainer(model, tokenizer, TrainingArguments(data_path='data/input.txt', out_path='checkpoints/base.pt')).train()

A trainer takes a model, its tokenizer and the options of its kind of training:

    Trainer       plain text (TrainingArguments): pretraining for a new model, fine-tuning for a trained one
    SFTTrainer    chat examples (SFTConfig)
    DPOTrainer    preference pairs (DPOConfig)
    GRPOTrainer   reinforcement learning with a reward that can be checked (GRPOConfig)

train() trains the model in place, saves it to args.out_path and returns the saved model's metrics. The model to
train is the one the trainer is given: the init_from and ref_from options of SFTConfig, DPOConfig and GRPOConfig
are only read by the commands (python -m charlm sft ...), which load their models from files. Every other option
applies, also dropout, which DPO and GRPO switch off by default.
"""
from .checkpoint import load_into
from .dpo import train_dpo
from .grpo import train_grpo
from .pretrain import train_on_text
from .sft import train_sft
from .training import resolve_device, set_seed, skip_if_finished


class Trainer:
    """ trains a model to predict the next token of the text files in args.data_path (a TrainingArguments) """

    def __init__(self, model, tokenizer, args, on_eval=None):
        """ on_eval(row, model, tokenizer) is called at every evaluation with the metrics just logged, e.g. to
        draw them while the model trains (see notebook.py) """
        self.model, self.tokenizer, self.args, self.on_eval = model, tokenizer, args, on_eval
        self.device = resolve_device(args.device)
        self.model.to(self.device)

    def train(self):
        """ train the model in place, save it to args.out_path and return the saved model's metrics.
        With args.resume, an interrupted run continues where it stopped, and a finished one is loaded into the
        model instead of being trained again """
        set_seed(self.args.seed)
        if skip_if_finished(self.args):
            meta = load_into(self.args.out_path, self.model, self.tokenizer)
        else:
            meta = self.run()
        self.model.eval()
        return {key: value for key, value in meta.items() if key not in ('config', 'finished')}

    def run(self):
        """ the training loop of this kind of training; returns the saved checkpoint's metadata """
        return train_on_text(self.args, self.model, self.tokenizer, self.device, self.on_eval)


class SFTTrainer(Trainer):
    """ supervised fine-tuning: teaches a model to answer chat messages from examples (args: an SFTConfig) """

    def run(self):
        return train_sft(self.args, self.model, self.tokenizer, self.device, self.on_eval)


class DPOTrainer(Trainer):
    """ Direct Preference Optimization: makes the chosen replies of preference pairs more likely than the rejected
    ones (args: a DPOConfig). ref_model is the frozen model the trained one is kept close to; without one it is
    the model itself as it is before training """

    def __init__(self, model, tokenizer, args, on_eval=None, ref_model=None):
        super().__init__(model, tokenizer, args, on_eval)
        self.ref_model = ref_model

    def run(self):
        return train_dpo(self.args, self.model, self.tokenizer, self.device, self.on_eval, self.ref_model)


class GRPOTrainer(Trainer):
    """ Group Relative Policy Optimization: reinforcement learning on replies that are scored as right or wrong
    (args: a GRPOConfig). ref_model is the frozen model the trained one is kept close to; without one it is the
    model itself as it is before training """

    def __init__(self, model, tokenizer, args, on_eval=None, ref_model=None):
        super().__init__(model, tokenizer, args, on_eval)
        self.ref_model = ref_model

    def run(self):
        return train_grpo(self.args, self.model, self.tokenizer, self.device, self.on_eval, self.ref_model)
