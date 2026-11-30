"""B2: text CNN. 128-d embeddings, 1-D convs (widths 3/4/5, 128 filters each), global max-pool,
64-unit dense layer, dropout 0.3, single logit. Input length 256 tokens."""
import torch, torch.nn as nn, torch.nn.functional as F

class TextCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, widths=(3, 4, 5), filters=128, hidden=64, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, filters, w) for w in widths)
        self.fc = nn.Linear(filters * len(widths), hidden)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):                                   # x: (B, 256) int64
        e = self.emb(x).transpose(1, 2)                     # (B, 128, 256)
        h = torch.cat([F.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)   # (B, 384)
        return self.out(self.drop(F.relu(self.fc(h)))).squeeze(1)                    # logits (B,)
