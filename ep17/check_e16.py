# Check the E16 exercise: n_head = 1 instead of 4 in train_block.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from block import Block

text = open("data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
block_size, d, lr, B = 8, 16, 0.5, 32
data = torch.tensor([stoi[ch] for ch in train])
X = torch.stack([data[i : i + block_size] for i in range(len(data) - block_size)])
Y = torch.stack([data[i + 1 : i + block_size + 1] for i in range(len(data) - block_size)])

class TinyTransformer(nn.Module):
    def __init__(self, n_head):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(block_size, d)
        self.block = Block(d, n_head, block_size)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, V)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T))
        return self.out(self.ln(self.block(x)))

def get_loss(model, Xb, Yb):
    return F.cross_entropy(model(Xb).view(-1, V), Yb.view(-1))

for n_head in (4, 1):
    torch.manual_seed(27)
    model = TinyTransformer(n_head)
    n = sum(p.numel() for p in model.parameters())
    print(f"n_head = {n_head} ({n} numbers to learn)")
    for step in range(1000 + 1):
        if step in (0, 100, 500, 1000):
            with torch.no_grad():
                print("  step", step, "loss", f"{get_loss(model, X, Y).item():.2f}")
        if step == 1000:
            break
        ix = torch.randint(0, len(X), (B,))
        loss = get_loss(model, X[ix], Y[ix])
        for p in model.parameters():
            p.grad = None
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
