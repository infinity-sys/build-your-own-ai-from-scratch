import os
import torch
from tiny_gpt import TinyGPT

text = open("data/proverbs.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
V = len(chars)

block_size, d, n_head, n_layer = 8, 32, 4, 2
model = TinyGPT(V, d, n_head, n_layer, block_size)
state = torch.load("proverbs_gpt.pt", weights_only=True)
model.load_state_dict(state)
model.eval()

size_kb = os.path.getsize("proverbs_gpt.pt") / 1024
print(f"Loaded proverbs_gpt.pt ({size_kb:.1f} KB, {len(state)} tensors)")

torch.manual_seed(18)
for prompt in ("the ", "whoever ", "patience"):
    ids = torch.tensor([[stoi[c] for c in prompt]])
    out = model.generate(ids, max_new=44)[0].tolist()
    txt = "".join(itos[i] for i in out).replace("\n", " / ")
    print(f"  [{prompt}] -> {txt}")
