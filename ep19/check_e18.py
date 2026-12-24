# Episode 19: checking the Episode 18 "your turn"
import torch
import torch.nn.functional as F
from tiny_gpt import TinyGPT

text = open("data/proverbs.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)

data = torch.tensor([stoi[ch] for ch in text])
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

block_size, n_head, n_layer = 8, 4, 2
B, max_steps, lr = 32, 800, 3e-3
eval_iters = 20

def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(0, len(src) - block_size, (B,))
    x = torch.stack([src[i : i + block_size] for i in ix])
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix])
    return x, y

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            logits = model(xb)
            losses[k] = F.cross_entropy(logits.view(-1, V), yb.view(-1))
        out[split] = losses.mean().item()
    model.train()
    return out

def train(d):
    torch.manual_seed(18)
    model = TinyGPT(V, d, n_head, n_layer, block_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"d = {d}: {n_params:,} params")
    hist = []
    for step in range(max_steps + 1):
        if step in (0, 100, 200, 400, 600, 800):
            losses = estimate_loss(model)
            hist.append((step, losses["train"], losses["val"]))
            print(f"  step {step:4} | train {losses['train']:.2f} | val {losses['val']:.2f}")
        if step == max_steps:
            break
        xb, yb = get_batch("train")
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, V), yb.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return hist

big = train(32)
small = train(16)
print()
for (s, tb, vb), (_, ts, vs) in zip(big, small):
    print(f"step {s:4} | d=32: {tb:.2f}/{vb:.2f} | d=16: {ts:.2f}/{vs:.2f}")
