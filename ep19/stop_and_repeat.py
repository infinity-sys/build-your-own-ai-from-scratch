# Episode 19: greedy decoding, repetition, and stopping at the end of a proverb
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

@torch.no_grad()
def generate(prompt, max_new, temperature=1.0, top_k=None, greedy=False, stop_at_newline=False):
    idx = encode(prompt)
    for _ in range(max_new):
        logits = model(idx[:, -block_size:])[:, -1, :]
        if greedy:
            nxt = logits.argmax(dim=-1, keepdim=True)   # always the most likely letter
        else:
            logits = logits / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, top_k)
                logits = logits.masked_fill(logits < values[:, -1:], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, nxt), dim=1)
        if stop_at_newline and nxt.item() == NEWLINE:
            break
    return "".join(itos[i] for i in idx[0].tolist())

print("Greedy: always pick the most likely letter (60 new letters)")
for prompt in ("\n", "\nthe ", "\npatience"):
    print(f"  [{show(prompt)}] -> {show(generate(prompt, 60, greedy=True))}")

print()
print("Sampling with temperature = 0.8, stopping at the end of the proverb:")
for run in range(3):
    torch.manual_seed(19 + run)
    print(f"  {show(generate('\n', 150, temperature=0.8, stop_at_newline=True)).strip(' /')}")

print()
print("Five proverbs: start newline, T = 0.3, top_k = 3, stop at newline")
for run in range(5):
    torch.manual_seed(100 + run)
    out = generate("\n", 150, temperature=0.3, top_k=3, stop_at_newline=True)
    print(f"  {run + 1}: {out.strip()}")
