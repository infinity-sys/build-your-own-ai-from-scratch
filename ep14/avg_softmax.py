import torch

x = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0],
                  [5.0, 0.0],
                  [1.0, 6.0]])
T = len(x)

tril = torch.tril(torch.ones(T, T))
wei = torch.zeros(T, T)
wei = wei.masked_fill(tril == 0, float("-inf"))
print("scores before softmax:")
for row in wei.tolist():
    print("  ", " ".join(f"{w:5.1f}" for w in row))
wei = torch.softmax(wei, dim=1)
xbow3 = wei @ x

print("weights after softmax:")
for row in wei.tolist():
    print("  ", " ".join(f"{w:.2f}" for w in row))
xbow2 = (tril / tril.sum(dim=1, keepdim=True)) @ x
print("same as the matrix:", torch.allclose(xbow3, xbow2))
