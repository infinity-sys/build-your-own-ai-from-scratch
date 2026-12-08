import torch

x = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0],
                  [5.0, 0.0],
                  [1.0, 6.0]])
T = len(x)

tril = torch.tril(torch.ones(T, T))
wei = tril / tril.sum(dim=1, keepdim=True)
xbow2 = wei @ x

print("weights (row t = how much each letter counts):")
for row in wei.tolist():
    print("  ", " ".join(f"{w:.2f}" for w in row))
print("averages:")
for p, q in xbow2.tolist():
    print(f"   {p:.2f} {q:.2f}")
loop = torch.stack([x[:t + 1].mean(dim=0) for t in range(T)])
print("same as the loop:", torch.allclose(xbow2, loop))
