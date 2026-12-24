import torch
import torch.nn as nn
import torch.nn.functional as F
from block import Block

class TinyGPT(nn.Module):
    def __init__(self, V, d, n_head, n_layer, block_size):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(block_size, d)
        self.blocks = nn.Sequential(
            *[Block(d, n_head, block_size) for _ in range(n_layer)]
        )
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, V)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T))
        x = self.blocks(x)
        return self.out(self.ln(x))

    @torch.no_grad()
    def generate(self, idx, max_new):
        for _ in range(max_new):
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx

if __name__ == "__main__":
    torch.manual_seed(17)
    model = TinyGPT(V=27, d=16, n_head=4, n_layer=2, block_size=8)
    idx = torch.randint(0, 27, (2, 8))
    x = model.tok(idx) + model.pos(torch.arange(8))
    h = model.blocks(x)
    logits = model.out(model.ln(h))
    print("idx in:      ", tuple(idx.shape))
    print("tok + pos:   ", tuple(x.shape))
    print("after blocks:", tuple(h.shape))
    print("logits out:  ", tuple(logits.shape))
    print()
    parts = [
        ("tok (27 x 16)", model.tok),
        ("pos (8 x 16)", model.pos),
        ("blocks (x2)", model.blocks),
        ("ln (final)", model.ln),
        ("out (16 to 27)", model.out),
    ]
    total = 0
    for name, mod in parts:
        n = sum(p.numel() for p in mod.parameters())
        total += n
        print(f"  {name:16} {n:5}")
    print(f"  {'TOTAL':16} {total:5}")
