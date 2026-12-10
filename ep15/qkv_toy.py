import torch

x = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0],
                  [5.0, 0.0],
                  [1.0, 6.0]])
T, d = x.shape
Wq = torch.tensor([[0.5, 0.0], [0.0, 0.5]])
Wk = torch.tensor([[0.5, 0.0], [0.0, -0.2]])
Wv = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
q = x @ Wq
k = x @ Wk
v = x @ Wv

scores = q @ k.T * d**-0.5
tril = torch.tril(torch.ones(T, T))
scores = scores.masked_fill(tril == 0, float("-inf"))
wei = torch.softmax(scores, dim=1)
out = wei @ v

print("scores (question times label):")
for row in scores.tolist():
    print("  ", " ".join(f"{s:5.2f}" for s in row))
print("weights after softmax:")
for row in wei.tolist():
    print("  ", " ".join(f"{w:.2f}" for w in row))
space = [round(o, 2) for o in out[3].tolist()]
print("output for the space:", space)
