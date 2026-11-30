"""Dataset / loader for the CNN. Works for the frozen splits and for the stress parquet (same schema)."""
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader

class EmailDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.x = torch.tensor(np.array([tokenizer.encode(t) for t in df.text]), dtype=torch.long)
        self.y = torch.tensor(df.label.to_numpy(), dtype=torch.float32)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]

def make_loader(df, tokenizer, batch_size=64, shuffle=False, seed=42):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(EmailDataset(df, tokenizer), batch_size=batch_size, shuffle=shuffle, generator=g)
