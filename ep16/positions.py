import torch
import torch.nn as nn

torch.manual_seed(16)
stoi = {"n": 0, "o": 1, "t": 2}
d = 4
tok = nn.Embedding(3, d)
pos = nn.Embedding(3, d)

def rows(word, use_pos):
    ids = torch.tensor([stoi[ch] for ch in word])
    x = tok(ids)
    if use_pos:
        x = x + pos(torch.arange(len(word)))
    return x

for use_pos in (False, True):
    print("with positions:" if use_pos else "without positions:")
    a = rows("not", use_pos)[0]
    b = rows("ton", use_pos)[2]
    print("  n in not:", " ".join(f"{v:5.2f}" for v in a.tolist()))
    print("  n in ton:", " ".join(f"{v:5.2f}" for v in b.tolist()))
    print("  same?", torch.allclose(a, b))
