# Episode 20: load the trained proverb GPT and complete a prompt (shared by the chat apps)
import os
import torch
import torch.nn.functional as F
from tiny_gpt import TinyGPT

HERE = os.path.dirname(os.path.abspath(__file__))   # the folder of this file

text = open(os.path.join(HERE, "data", "proverbs.txt"), encoding="utf-8").read()
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
V = len(chars)
NEWLINE = stoi["\n"]   # the line break that ends every proverb

block_size, d, n_head, n_layer = 8, 32, 4, 2
model = TinyGPT(V, d, n_head, n_layer, block_size)
model.load_state_dict(torch.load(os.path.join(HERE, "proverbs_gpt.pt"), weights_only=True))
model.eval()

@torch.no_grad()
def complete(prompt, max_new=150, temperature=0.5, top_k=3):
    idx = torch.tensor([[stoi[c] for c in prompt]])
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

def make_prompt(message):
    prompt = message.strip().lower()          # our proverbs are lowercase
    if not prompt.startswith("\n"):
        prompt = "\n" + prompt                # starts after a line break
    return prompt

def unknown_chars(prompt):
    return sorted(set(c for c in prompt if c not in stoi))
