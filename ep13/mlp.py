import torch
import torch.nn as nn

text = open("../data/proverbs.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
d = 10
H = 32
block_size = 3

torch.manual_seed(27)
emb = nn.Embedding(V, d)
W1 = torch.randn(block_size * d, H)
b1 = torch.randn(H)
W2 = torch.randn(H, V)
b2 = torch.randn(V)

ctx = [stoi[ch] for ch in "not"]
x = torch.tensor([ctx])
e = emb(x)
cat = torch.cat((e[:, 0], e[:, 1], e[:, 2]), dim=1)
h = torch.tanh(cat @ W1 + b1)
logits = h @ W2 + b2
print("context: not")
print("emb shape:", tuple(e.shape))
print("joined shape:", tuple(cat.shape))
print("hidden shape:", tuple(h.shape))
print("logits shape:", tuple(logits.shape))
