import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("../data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
xs, ys = [], []
for a, b in zip(train, train[1:]):
    xs.append(stoi[a])
    ys.append(stoi[b])
xs, ys = torch.tensor(xs), torch.tensor(ys)

torch.manual_seed(27)
d = 2
emb = nn.Embedding(V, d)
W = torch.randn(d, V, requires_grad=True)
lr = 5
for step in range(200):
    loss = F.cross_entropy(emb(xs) @ W, ys)
    emb.zero_grad()
    W.grad = None
    loss.backward()
    emb.weight.data -= lr * emb.weight.grad
    W.data -= lr * W.grad

def lab(ch):
    if ch == "\n":
        return "\\n"
    if ch == " ":
        return "space"
    return ch

print("character   x      y")
for ch in chars:
    x, y = emb.weight[stoi[ch]].tolist()
    print(f"{lab(ch):<10} {x:6.2f} {y:6.2f}")
