# Episode 19: why the same prompt gives different answers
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

@torch.no_grad()
def next_probs(prompt):
    idx = encode(prompt)
    logits = model(idx[:, -block_size:])[:, -1, :]  # next-letter scores
    return logits[0], F.softmax(logits[0], dim=-1)

logits, probs = next_probs(prompt)
print(f"After {prompt!r}, the 5 most likely next letters:")
top = torch.topk(probs, 5)
for p, i in zip(top.values, top.indices):
    ch = itos[i.item()]
    print(f"  {ch!r:5} logit {logits[i].item():6.2f}   probability {p.item():.3f}")
print(f"  sum of all {V} probabilities: {probs.sum().item():.3f}")

print()
print("Three runs from 'patience ', each with a different seed:")
for run, seed in enumerate((1, 2, 3)):
    torch.manual_seed(seed)
    out = model.generate(encode("patience "), max_new=40)[0].tolist()
    print(f"  run {run + 1}: {show(''.join(itos[i] for i in out))}")

print()
print("Same three runs with torch.manual_seed(19) before each run:")
for run in range(3):
    torch.manual_seed(19)
    out = model.generate(encode("patience "), max_new=40)[0].tolist()
    print(f"  run {run + 1}: {show(''.join(itos[i] for i in out))}")
