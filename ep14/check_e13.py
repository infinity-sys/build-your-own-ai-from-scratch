# Checks the E13 "your turn": H = 64 instead of 32.
import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("../data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
block_size = 3
d = 10
H = 64
lr = 1
B = 32
xs, ys = [], []
for i in range(block_size, len(train)):
    xs.append([stoi[ch] for ch in train[i - block_size : i]])
    ys.append(stoi[train[i]])
X, Y = torch.tensor(xs), torch.tensor(ys)

def get_batch(X, Y, B):
    ix = torch.randint(0, len(X), (B,))
    return X[ix], Y[ix]

def full_loss(emb, W1, b1, W2, b2, X, Y):
    e = emb(X)
    cat = torch.cat((e[:, 0], e[:, 1], e[:, 2]), dim=1)
    h = torch.tanh(cat @ W1 + b1)
    return F.cross_entropy(h @ W2 + b2, Y)

torch.manual_seed(27)
emb = nn.Embedding(V, d)
W1 = torch.randn(block_size * d, H, requires_grad=True)
b1 = torch.randn(H, requires_grad=True)
W2 = torch.randn(H, V, requires_grad=True)
b2 = torch.randn(V, requires_grad=True)
params = [emb.weight, W1, b1, W2, b2]

for step in range(201):
    if step in (0, 50, 100, 200):
        with torch.no_grad():
            loss = full_loss(emb, W1, b1, W2, b2, X, Y)
        print("step", step, "loss", f"{loss.item():.2f}")
    if step == 200:
        break
    Xb, Yb = get_batch(X, Y, B)
    e = emb(Xb)
    cat = torch.cat((e[:, 0], e[:, 1], e[:, 2]), dim=1)
    h = torch.tanh(cat @ W1 + b1)
    loss = F.cross_entropy(h @ W2 + b2, Yb)
    for p in params:
        p.grad = None
    loss.backward()
    for p in params:
        p.data -= lr * p.grad
