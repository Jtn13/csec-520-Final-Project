"""Word-level tokenizer for the text CNN. Vocabulary is built from the TRAIN split only."""
import json, re
from collections import Counter

PAD, UNK = "<pad>", "<unk>"
MAX_LEN = 256
_TOK = re.compile(r"<num>|<email>|<phone>|url_[a-z0-9_]+|[a-z]+(?:'[a-z]+)?|[^\sa-z0-9]")

def tokenize(text: str) -> list[str]:
    return _TOK.findall(text)

class Tokenizer:
    def __init__(self, vocab: dict[str, int] | None = None, max_len: int = MAX_LEN):
        self.vocab, self.max_len = vocab, max_len

    @classmethod
    def fit(cls, train_texts, min_freq: int = 2, max_vocab: int = 30_000, max_len: int = MAX_LEN):
        c = Counter(t for x in train_texts for t in tokenize(x))   # train texts only
        words = [w for w, n in c.most_common(max_vocab - 2) if n >= min_freq]
        return cls({PAD: 0, UNK: 1, **{w: i + 2 for i, w in enumerate(words)}}, max_len)

    def encode(self, text: str) -> list[int]:
        ids = [self.vocab.get(t, 1) for t in tokenize(text)[: self.max_len]]
        return ids + [0] * (self.max_len - len(ids))

    def save(self, path): json.dump({"max_len": self.max_len, "vocab": self.vocab}, open(path, "w"))
    @classmethod
    def load(cls, path): d = json.load(open(path)); return cls(d["vocab"], d["max_len"])
