"""Tokenizers: turning text into token ids and back.

    char   one token per character (the default)
    byte   one token per UTF-8 byte: 256 tokens are enough for any text in any language
    bpe    byte-pair encoding: starts from the bytes and learns the most frequent pairs of neighbouring tokens as
           new tokens, until the vocabulary has vocab_size tokens. A common word becomes one token; a rare one is
           spelled out in pieces

Every tokenizer also has a few special tokens that mark the parts of a chat conversation. train_tokenizer builds
one for a corpus, and a checkpoint stores its tokenizer (to_dict), so a model always comes with the right one.
"""
import re
from collections import Counter, defaultdict

# the default special tokens mark the parts of a chat conversation
PAD = "<|pad|>"  # fills the end of shorter sequences in a batch
USER = "<|user|>"  # starts the user's message
ASSISTANT = "<|assistant|>"  # starts the model's reply
END = "<|end|>"  # ends the model's reply
DEFAULT_SPECIAL_TOKENS = (PAD, USER, ASSISTANT, END)

# reasoning tokens wrap a step-by-step scratchpad before the final answer:
#   <|assistant|><|think|>7+5+0=12 A=2, 4+8+1=13 A=132 => 132<|/think|>132<|end|>
# they are appended to a tokenizer only when a model is taught to reason (see add_special_tokens)
THINK = "<|think|>"
END_THINK = "<|/think|>"
REASONING_TOKENS = (THINK, END_THINK)

# newline plus every printable ASCII character, so any English text, digit or symbol can be encoded
DEFAULT_CHARS = "\n" + "".join(chr(i) for i in range(32, 127))

# bpe looks for pairs inside these pieces only, so a token never spans two words: a word or a run of punctuation,
# each with the space before it, or a run of whitespace. The pieces of a text join back into exactly that text
WORDS = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def unknown_character(c):
    return ValueError(f"character {c!r} is not in the tokenizer's vocabulary: a char tokenizer only knows the "
                      f"characters of the text it was made for (a byte or bpe tokenizer can encode any text)")


class Tokenizer:
    """ what the tokenizers share: the special tokens, and encoding text that contains their markers.
    A subclass defines vocab_size, encode_text, decode, add_special_tokens, to_dict and from_dict """
    kind = None  # 'char', 'byte' or 'bpe'

    @staticmethod
    def from_pretrained(path):
        """ the tokenizer of the model saved at path """
        import torch  # only this method needs it: the tokenizers themselves are plain Python
        return tokenizer_from_dict(torch.load(path, map_location='cpu', weights_only=True)['tokenizer'])

    def _set_special(self, special):
        self.special = dict(special)  # special token -> id
        self.special_tokens = list(self.special)
        self._special_pattern = re.compile('(' + '|'.join(map(re.escape, self.special)) + ')')

    @property
    def pad_id(self):
        return self.special[PAD]

    @property
    def user_id(self):
        return self.special[USER]

    @property
    def assistant_id(self):
        return self.special[ASSISTANT]

    @property
    def end_id(self):
        return self.special[END]

    @property
    def has_reasoning_tokens(self):
        return all(t in self.special for t in REASONING_TOKENS)

    def encode(self, text, allow_special=True):
        """ text -> list of ids. allow_special says which markers like <|end|> become their special token id:
        True (all of this tokenizer's special tokens), False (none: markers are encoded as plain text)
        or a collection of special token strings """
        if allow_special is True:
            allowed = set(self.special)
        elif allow_special is False:
            allowed = set()
        else:
            allowed = set(allow_special) & set(self.special)
        ids = []
        for piece in (self._special_pattern.split(text) if allowed else [text]):
            if piece in allowed:
                ids.append(self.special[piece])
            else:
                ids += self.encode_text(piece)
        return ids


class CharTokenizer(Tokenizer):
    """ one token per character. The special tokens get the first ids, then the characters in sorted order """
    kind = 'char'

    def __init__(self, chars=DEFAULT_CHARS, special_tokens=DEFAULT_SPECIAL_TOKENS):
        self._build(list(special_tokens) + sorted(set(chars)), special_tokens)

    def _build(self, itos, special_tokens):
        self.itos = list(itos)  # id -> token
        self.stoi = {s: i for i, s in enumerate(self.itos)}  # token -> id
        self._set_special({t: self.stoi[t] for t in special_tokens})
        self.chars = [t for t in self.itos if t not in self.special]

    @classmethod
    def from_text(cls, text, special_tokens=DEFAULT_SPECIAL_TOKENS):
        """ the default characters plus any other character that appears in the text """
        return cls(set(DEFAULT_CHARS) | set(text), special_tokens)

    def add_special_tokens(self, tokens):
        """ append the tokens that are missing after every existing id, so existing ids never change
        (the model's embedding must then grow too: Transformer.resize_vocab). Returns how many were added """
        new = [t for t in tokens if t not in self.special]
        if new:
            self._build(self.itos + new, self.special_tokens + new)
        return len(new)

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode_text(self, text):
        """ plain text (no special tokens) -> list of ids """
        try:
            return [self.stoi[c] for c in text]
        except KeyError as e:
            raise unknown_character(e.args[0]) from None

    def decode(self, ids, skip_special=False):
        """ list of ids -> text """
        skip = set(self.special.values()) if skip_special else ()
        return ''.join(self.itos[i] for i in map(int, ids) if i not in skip)

    def token_text(self, i):
        """ the text of one token, for showing what a tokenizer does """
        return self.itos[i]

    def to_dict(self):
        n = len(self.special_tokens)
        if self.itos[:n] == self.special_tokens and self.itos[n:] == sorted(self.chars):  # the original layout
            return {'type': 'char', 'chars': ''.join(self.chars), 'special_tokens': self.special_tokens}
        return {'type': 'char', 'itos': self.itos, 'special_tokens': self.special_tokens}  # tokens were appended

    @classmethod
    def from_dict(cls, d):
        tokenizer = cls.__new__(cls)
        if 'itos' in d:
            tokenizer._build(d['itos'], d['special_tokens'])
        else:
            tokenizer._build(list(d['special_tokens']) + sorted(set(d['chars'])), d['special_tokens'])
        return tokenizer


def merge(ids, pair, new_id):
    """ replace every occurrence of pair (two neighbouring ids) in the list ids with new_id """
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer(Tokenizer):
    """ byte-pair encoding over UTF-8 bytes. Ids 0-255 are the bytes, each merge adds one token made of two
    existing ones, and the special tokens come last. Without merges it is a plain byte tokenizer """

    def __init__(self, merges=(), special_tokens=DEFAULT_SPECIAL_TOKENS):
        self.merges = [tuple(pair) for pair in merges]  # the two ids each learned token is made of, in order
        self._merge_id = {pair: 256 + i for i, pair in enumerate(self.merges)}  # pair -> the token it becomes
        self.vocab = [bytes([b]) for b in range(256)]  # id -> the bytes the token stands for
        for left, right in self.merges:
            self.vocab.append(self.vocab[left] + self.vocab[right])
        self._word_ids = {}  # the ids of every word encoded so far (a text repeats its words)
        self._set_special_tokens(special_tokens)

    def _set_special_tokens(self, special_tokens):
        first = 256 + len(self.merges)
        self.vocab = self.vocab[:first] + [t.encode() for t in special_tokens]
        self._set_special({t: first + i for i, t in enumerate(special_tokens)})

    @property
    def kind(self):
        return 'bpe' if self.merges else 'byte'

    @classmethod
    def train(cls, texts, vocab_size, special_tokens=DEFAULT_SPECIAL_TOKENS):
        """ learn merges from texts (an iterable of strings) until the vocabulary has vocab_size tokens.
        Each step turns the most frequent pair of neighbouring tokens into one new token. Pairs are counted
        inside words (see WORDS), so the text is first reduced to its distinct words and how often each occurs,
        and a step only has to update the words that contain the merged pair """
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError(f"vocab_size {vocab_size} is too small for bpe: the 256 bytes and "
                             f"{len(special_tokens)} special tokens already need {256 + len(special_tokens)}")
        counts = Counter()
        for text in texts:
            counts.update(WORDS.findall(text))
        words = [list(word.encode()) for word in counts]  # each distinct word as a list of ids (bytes at first)
        freqs = list(counts.values())  # how often each word occurs
        pair_freq = defaultdict(int)  # pair of neighbouring ids -> how often it occurs in the texts
        pair_words = defaultdict(set)  # pair -> the words that (may) contain it
        for w, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_freq[pair] += freqs[w]
                pair_words[pair].add(w)

        merges = []
        while len(merges) < n_merges and pair_freq:
            best = max(pair_freq, key=pair_freq.get)
            if pair_freq[best] < 2:
                break  # no pair occurs twice: the texts are too small for a bigger vocabulary
            new_id = 256 + len(merges)
            merges.append(best)
            for w in pair_words.pop(best):
                for pair in zip(words[w], words[w][1:]):
                    pair_freq[pair] -= freqs[w]
                words[w] = merge(words[w], best, new_id)
                for pair in zip(words[w], words[w][1:]):
                    pair_freq[pair] += freqs[w]
                    pair_words[pair].add(w)
            del pair_freq[best]
        if len(merges) < n_merges:
            print(f"note: the text only supports {256 + len(merges) + len(special_tokens)} bpe tokens, fewer "
                  f"than vocab_size {vocab_size}")
        return cls(merges, special_tokens)

    def add_special_tokens(self, tokens):
        """ append the tokens that are missing after every existing id, so existing ids never change
        (the model's embedding must then grow too: Transformer.resize_vocab). Returns how many were added """
        new = [t for t in tokens if t not in self.special]
        if new:
            self._set_special_tokens(self.special_tokens + new)
        return len(new)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode_text(self, text):
        """ plain text (no special tokens) -> list of ids """
        ids = []
        for word in WORDS.findall(text):
            if word not in self._word_ids:
                self._word_ids[word] = self._encode_word(word)
            ids += self._word_ids[word]
        return ids

    def _encode_word(self, word):
        """ start from the word's bytes and apply the merges in the order they were learned """
        ids = list(word.encode())
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self._merge_id.get(p, float('inf')))
            if pair not in self._merge_id:
                break
            ids = merge(ids, pair, self._merge_id[pair])
        return ids

    def decode(self, ids, skip_special=False):
        """ list of ids -> text. Bytes that don't form a character (a model can sample those) show as U+FFFD """
        skip = set(self.special.values()) if skip_special else ()
        return b''.join(self.vocab[i] for i in map(int, ids) if i not in skip).decode(errors='replace')

    def token_text(self, i):
        """ the text of one token. A token can be one byte of a longer character, which shows as e.g. \\xc3 """
        return self.vocab[i].decode(errors='backslashreplace')

    def to_dict(self):
        return {'type': self.kind, 'merges': [list(pair) for pair in self.merges],
                'special_tokens': self.special_tokens}

    @classmethod
    def from_dict(cls, d):
        return cls(d['merges'], d['special_tokens'])


def train_tokenizer(kind, texts=(), vocab_size=1024, files=None):
    """ a new tokenizer of the given kind for texts (a string or an iterable of strings) or for text files
    (anything a data_path can be: a file, a directory, a pattern or a list of these).
    char: the default characters plus every character in the texts. byte: always the same 256 bytes.
    bpe: learns vocab_size tokens from the texts """
    if files is not None:
        from .data import read_texts  # imported here because data.py imports this module
        texts = read_texts(files)
    elif isinstance(texts, str):
        texts = [texts]
    if kind == 'char':
        chars = set(DEFAULT_CHARS)
        for text in texts:
            chars |= set(text)
        return CharTokenizer(chars)
    if kind == 'byte':
        return BPETokenizer()
    if kind == 'bpe':
        return BPETokenizer.train(texts, vocab_size)
    raise ValueError(f"unknown tokenizer {kind!r}; choose char, byte or bpe")


def tokenizer_from_dict(d):
    """ rebuild a tokenizer from its to_dict(). A dict without a type holds a char tokenizer: it was saved
    before there were other kinds """
    return {'char': CharTokenizer, 'byte': BPETokenizer, 'bpe': BPETokenizer}[d.get('type', 'char')].from_dict(d)
