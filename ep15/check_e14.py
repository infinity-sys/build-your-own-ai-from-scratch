# Checks the E14 "your turn": block_size = 16 instead of 8.
import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("../data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
block_size = 16
d = 10
lr = 5
B = 32
data = torch.tensor([stoi[ch] for ch in train])
X, Y = [], []
for i in range(len(data) - block_size):
    X.append(data[i : i + block_size])
    Y.append(data[i + 1 : i + block_size + 1])
X, Y = torch.stack(X), torch.stack(Y)
tril = torch.tril(torch.ones(block_size, block_size))
wei = tril / tril.sum(dim=1, keepdim=True)

def forward(emb, W, b, Xb, use_avg):
    x = emb(Xb)
    if use_avg:
        xbow = wei @ x
    else:
        xbow = torch.zeros_like(x)
    return torch.cat((x, xbow), dim=2) @ W + b

def get_loss(emb, W, b, Xb, Yb, use_avg):
    logits = forward(emb, W, b, Xb, use_avg)
    return F.cross_entropy(logits.view(-1, V), Yb.view(-1))

for use_avg in (False, True):
    print("with the average" if use_avg else "last letter only")
    torch.manual_seed(27)
    emb = nn.Embedding(V, d)
    W = torch.randn(2 * d, V, requires_grad=True)
    b = torch.zeros(V, requires_grad=True)
    params = [emb.weight, W, b]
    for step in range(201):
        if step in (0, 50, 100, 200):
            with torch.no_grad():
                loss = get_loss(emb, W, b, X, Y, use_avg)
            print("  step", step, "loss", f"{loss.item():.2f}")
        if step == 200:
            break
        ix = torch.randint(0, len(X), (B,))
        loss = get_loss(emb, W, b, X[ix], Y[ix], use_avg)
        for p in params:
            p.grad = None
        loss.backward()
        for p in params:
            p.data -= lr * p.grad
