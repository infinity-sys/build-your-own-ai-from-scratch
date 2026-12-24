# Episode 19: top-k sampling = keep only the k most likely next letters
import torch
import torch.nn.functional as F
from tiny_gpt import TinyGPT

text = open("data/proverbs.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
V = len(chars)
NEWLINE = stoi["\n"]   # the line break that ends every proverb

block_size, d, n_head, n_layer = 8, 32, 4, 2
model = TinyGPT(V, d, n_head, n_layer, block_size)
model.load_state_dict(torch.load("proverbs_gpt.pt", weights_only=True))
model.eval()

def show(s):
    return s.replace("\n", " / ")

def encode(s):
    return torch.tensor([[stoi[c] for c in s]])

prompt = "the h"
idx = encode(prompt)
with torch.no_grad():
    logits = model(idx[:, -block_size:])[:, -1, :][0]

k = 3
values, indices = torch.topk(logits, k)
print(f"After {prompt!r}, torch.topk(logits, {k}) keeps:")
for v, i in zip(values, indices):
    print(f"  {itos[i.item()]!r:5} logit {v.item():6.2f}")
filtered = logits.masked_fill(logits < values[-1], float("-inf"))
probs = F.softmax(filtered, dim=-1)
print(f"Masked the other {V - k} letters with -inf: probability 0")
for p, i in zip(*torch.topk(probs, k + 2)):
    print(f"  {itos[i.item()]!r:5} probability {p.item():.3f}")

@torch.no_grad()
def generate(prompt, max_new, temperature=1.0, top_k=None):
    idx = encode(prompt)
    for _ in range(max_new):
        logits = model(idx[:, -block_size:])[:, -1, :]
        logits = logits / temperature
        if top_k is not None:
            values, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(logits < values[:, -1:], float("-inf"))
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, nxt), dim=1)
    return "".join(itos[i] for i in idx[0].tolist())

print()
print("Rare picks (model chance < 5%), 300 runs x 60 letters:")
for top_k in (None, 5, 3):
    rare, total = 0, 0
    for run in range(300):
        torch.manual_seed(run)
        idx = encode("the ")
        for _ in range(60):
            with torch.no_grad():
                raw = model(idx[:, -block_size:])[:, -1, :]
            lg = raw / 1.5
            if top_k is not None:
                vals, _ = torch.topk(lg, top_k)
                lg = lg.masked_fill(lg < vals[:, -1:], float("-inf"))
            nxt = torch.multinomial(F.softmax(lg, dim=-1), num_samples=1)
            rare += F.softmax(raw, dim=-1)[0, nxt.item()].item() < 0.05
            total += 1
            idx = torch.cat((idx, nxt), dim=1)
    print(f"  top_k = {str(top_k):4}: {rare / 300:.2f} rare letters per 60")

for top_k in (None, 5, 3):
    print()
    print(f"temperature = 1.5, top_k = {top_k}")
    for run in range(3):
        torch.manual_seed(19 + run)
        out = generate("the ", 60, temperature=1.5, top_k=top_k)
        print(f"  {show(out)}")
