# Episode 20: checking the Episode 19 "your turn"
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

def encode(s):
    return torch.tensor([[stoi[c] for c in s]])

@torch.no_grad()
def complete(prompt, max_new=150, temperature=0.5, top_k=3):
    idx = encode(prompt)
    for _ in range(max_new):
        logits = model(idx[:, -block_size:])[:, -1, :]
        logits = logits / temperature
        values, _ = torch.topk(logits, top_k)
        logits = logits.masked_fill(logits < values[:, -1:], float("-inf"))
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        idx = torch.cat((idx, nxt), dim=1)
        if nxt.item() == NEWLINE:
            break
    return "".join(itos[i] for i in idx[0].tolist())

for seed in (19, 20, 21):
    torch.manual_seed(seed)
    print(f"seed {seed}: {complete('patience ').strip()}")
