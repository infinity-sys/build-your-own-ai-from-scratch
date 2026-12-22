import torch
import torch.nn as nn
import torch.nn.functional as F
from block import Head, Block

text = open("../data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
block_size = 8
d = 16
n_head = 4
lr = 0.5
B = 32
data = torch.tensor([stoi[ch] for ch in train])
X, Y = [], []
for i in range(len(data) - block_size):
    X.append(data[i : i + block_size])
    Y.append(data[i + 1 : i + block_size + 1])
X, Y = torch.stack(X), torch.stack(Y)

class OneHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.head = Head(d, d, block_size)
        self.out = nn.Linear(2 * d, V)

    def forward(self, idx):
        x = self.tok(idx)
        return self.out(torch.cat((x, self.head(x)), dim=-1))

class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(block_size, d)
        self.block = Block(d, n_head, block_size)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, V)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T))
        x = self.block(x)
        return self.out(self.ln(x))

def get_loss(model, Xb, Yb):
    logits = model(Xb)
    return F.cross_entropy(logits.view(-1, V), Yb.view(-1))

for name, Model in (("one head", OneHead),
                    ("transformer block", TinyTransformer)):
    torch.manual_seed(27)
    model = Model()
    n = sum(p.numel() for p in model.parameters())
    print(name, f"({n} numbers to learn)")
    for step in range(1000 + 1):
        if step in (0, 100, 500, 1000):
            with torch.no_grad():
                loss = get_loss(model, X, Y)
            print("  step", step, "loss", f"{loss.item():.2f}")
        if step == 1000:
            break
        ix = torch.randint(0, len(X), (B,))
        loss = get_loss(model, X[ix], Y[ix])
        for p in model.parameters():
            p.grad = None
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
