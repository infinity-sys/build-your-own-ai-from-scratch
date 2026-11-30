import torch
import torch.nn as nn

text = open("../data/proverbs.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)

torch.manual_seed(27)
d = 2
emb = nn.Embedding(V, d)
print("V, d:", V, d)
print("table shape:", tuple(emb.weight.shape))
t = stoi["t"]
print("index of t:", t)
print("emb(t):", [round(x, 3) for x in emb.weight[t].tolist()])
print("same by lookup:", [round(x, 3) for x in emb(torch.tensor([t]))[0].tolist()])
