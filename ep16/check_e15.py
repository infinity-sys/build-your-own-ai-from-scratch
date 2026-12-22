# Checks the E15 "your turn": head_size = 2 instead of 10.
import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("../data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
block_size = 8
d = 10
head_size = 2
lr = 2
B = 32
data = torch.tensor([stoi[ch] for ch in train])
X, Y = [], []
for i in range(len(data) - block_size):
    X.append(data[i : i + block_size])
    Y.append(data[i + 1 : i + block_size + 1])
X, Y = torch.stack(X), torch.stack(Y)
tril = torch.tril(torch.ones(block_size, block_size))
avg = tril / tril.sum(dim=1, keepdim=True)

class Head(nn.Module):
    def __init__(self, d, head_size):
        super().__init__()
        self.query = nn.Linear(d, head_size, bias=False)
        self.key = nn.Linear(d, head_size, bias=False)
        self.value = nn.Linear(d, head_size, bias=False)

    def forward(self, x):
        T = x.shape[1]
        q, k, v = self.query(x), self.key(x), self.value(x)
        wei = q @ k.transpose(-2, -1) * head_size ** -0.5
        wei = wei.masked_fill(tril[:T, :T] == 0, float("-inf"))
        return torch.softmax(wei, dim=-1) @ v

def get_loss(emb, head, W, b, Xb, Yb):
    x = emb(Xb)
    ctx = head(x) if head else avg @ x
    logits = torch.cat((x, ctx), dim=2) @ W + b
    return F.cross_entropy(logits.view(-1, V), Yb.view(-1))

for use_attn in (False, True):
    print("attention" if use_attn else "the average")
    torch.manual_seed(27)
    emb = nn.Embedding(V, d)
    if use_attn:
        head = Head(d, head_size)
        W = torch.randn(d + head_size, V, requires_grad=True)
    else:
        head = None
        W = torch.randn(2 * d, V, requires_grad=True)
    b = torch.zeros(V, requires_grad=True)
    params = [emb.weight, W, b]
    if head:
        params += list(head.parameters())
    for step in range(1000 + 1):
        if step in (0, 100, 500, 1000):
            with torch.no_grad():
                loss = get_loss(emb, head, W, b, X, Y)
            print("  step", step, "loss", f"{loss.item():.2f}")
        if step == 1000:
            break
        ix = torch.randint(0, len(X), (B,))
        loss = get_loss(emb, head, W, b, X[ix], Y[ix])
        for p in params:
            p.grad = None
        loss.backward()
        for p in params:
            p.data -= lr * p.grad
