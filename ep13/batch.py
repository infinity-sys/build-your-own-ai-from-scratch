import torch

text = open("../data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
block_size = 3
xs, ys = [], []
for i in range(block_size, len(train)):
    xs.append([stoi[ch] for ch in train[i - block_size : i]])
    ys.append(stoi[train[i]])
X, Y = torch.tensor(xs), torch.tensor(ys)

def get_batch(X, Y, B):
    ix = torch.randint(0, len(X), (B,))
    return X[ix], Y[ix]

torch.manual_seed(27)
B = 4
Xb, Yb = get_batch(X, Y, B)
print("all windows:", len(X))
print("batch size:", B)
print("Xb shape:", tuple(Xb.shape))
print("Yb shape:", tuple(Yb.shape))
print()
print("context  next")
for i in range(B):
    ctx = "".join(itos[int(x)] for x in Xb[i])
    print(repr(ctx), " ", repr(itos[int(Yb[i])]))
