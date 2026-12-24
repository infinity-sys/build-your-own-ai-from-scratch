# Episode 19: temperature = boldness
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

print(f"Next letter after {prompt!r} at different temperatures:")
print("  letter |  T=0.5 |  T=1.0 |  T=1.5")
rows = torch.topk(logits, 4).indices.tolist()
table = {T: F.softmax(logits / T, dim=-1) for T in (0.5, 1.0, 1.5)}
for i in rows:
    p5, p10, p15 = (table[T][i].item() for T in (0.5, 1.0, 1.5))
    print(f"  {itos[i]!r:6} | {p5:6.3f} | {p10:6.3f} | {p15:6.3f}")

@torch.no_grad()
def generate(prompt, max_new, temperature=1.0):
    idx = encode(prompt)
    for _ in range(max_new):
        logits = model(idx[:, -block_size:])[:, -1, :]
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, nxt), dim=1)
    return "".join(itos[i] for i in idx[0].tolist())

for T in (0.3, 0.7, 1.0, 1.5):
    print()
    print(f"temperature = {T}")
    for run in range(3):
        torch.manual_seed(19 + run)
        out = generate("the ", 60, temperature=T)
        print(f"  {show(out)}")
