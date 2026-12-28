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
        T = x.shape[1]
        q, k, v = self.query(x), self.key(x), self.value(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        return torch.softmax(wei, dim=-1) @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, d, n_head, block_size):
        super().__init__()
        size = d // n_head
        heads = [Head(d, size, block_size) for _ in range(n_head)]
        self.heads = nn.ModuleList(heads)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)

class FeedForward(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.ReLU(),
            nn.Linear(4 * d, d),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, d, n_head, block_size):
        super().__init__()
        self.sa = MultiHeadAttention(d, n_head, block_size)
        self.ffwd = FeedForward(d)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

if __name__ == "__main__":
    torch.manual_seed(16)
    block = Block(d=16, n_head=4, block_size=8)
    x = torch.randn(1, 8, 16) * 3 + 1
    print("one head:   ", tuple(block.sa.heads[0](x).shape))
    print("four heads: ", tuple(block.sa(x).shape))
    print("block in:   ", tuple(x.shape))
    print("block out:  ", tuple(block(x).shape))
    row, normed = x[0, 0], block.ln1(x)[0, 0]
    print("before layer norm: mean", f"{row.mean().item():.2f}",
          "spread", f"{row.std().item():.2f}")
    print("after layer norm:  mean", f"{normed.mean().item():.2f}",
          "spread", f"{normed.std().item():.2f}")
    n = sum(p.numel() for p in block.parameters())
    print("numbers to learn in one block:", n)
