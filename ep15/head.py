import torch
import torch.nn as nn

class Head(nn.Module):
    def __init__(self, d, head_size, block_size):
        super().__init__()
        self.query = nn.Linear(d, head_size, bias=False)
        self.key = nn.Linear(d, head_size, bias=False)
        self.value = nn.Linear(d, head_size, bias=False)
        tril = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("tril", tril)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = torch.softmax(wei, dim=-1)
        self.wei = wei
        return wei @ v

torch.manual_seed(15)
head = Head(d=10, head_size=6, block_size=8)
x = torch.randn(1, 4, 10)
out = head(x)
print("x shape:  ", tuple(x.shape))
print("out shape:", tuple(out.shape))
print("weights:")
for row in head.wei[0].tolist():
    print("  ", " ".join(f"{w:.2f}" for w in row))
