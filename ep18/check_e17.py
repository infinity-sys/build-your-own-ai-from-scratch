import torch
import torch.nn.functional as F
from tiny_gpt import TinyGPT

text = open("data/proverbs.txt", encoding="utf-8").read()
train = text[:int(0.9 * len(text))]
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
V = len(chars)
block_size, n_head, n_layer, lr, B = 8, 4, 2, 0.5, 32

data = torch.tensor([stoi[ch] for ch in train])
X = torch.stack([data[i : i + block_size] for i in range(len(data) - block_size)])
Y = torch.stack([data[i + 1 : i + block_size + 1] for i in range(len(data) - block_size)])

def sample(model, start="the ", n=60):
    ids = torch.tensor([[stoi[c] for c in start]])
    out = model.generate(ids, max_new=n)[0].tolist()
    return "".join(itos[i] for i in out).replace("\n", " / ")

for d in (16, 32):
    torch.manual_seed(27)
    model = TinyGPT(V, d, n_head, n_layer, block_size)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"d = {d:2} -> {n_params:,} parameters")
    _ = sample(model)  # match E17 RNG state before training
    for step in range(1001):
        if step in (0, 100, 500, 1000):
            with torch.no_grad():
                loss = F.cross_entropy(model(X).view(-1, V), Y.view(-1))
            print(f"  step {step:4} loss {loss.item():.2f}")
        if step == 1000:
            break
        ix = torch.randint(0, len(X), (B,))
        loss = F.cross_entropy(model(X[ix]).view(-1, V), Y[ix].view(-1))
        for p in model.parameters():
            p.grad = None
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
    print("  after:", sample(model)[:56])
