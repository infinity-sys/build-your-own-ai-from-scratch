import torch

# 4 letters of "the monkey": t, h, e, space
# each letter has 2 made-up numbers, easy to check
x = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0],
                  [5.0, 0.0],
                  [1.0, 6.0]])
T = len(x)

xbow = torch.zeros(T, 2)
for t in range(T):
    past = x[:t + 1]
    xbow[t] = past.mean(dim=0)

print("pos  letter numbers   average so far")
for t, ch in enumerate(["t", "h", "e", " "]):
    a, b = x[t].tolist()
    p, q = xbow[t].tolist()
    print(f"{t}    {ch!r}    {a:.1f} {b:.1f}    {p:.2f} {q:.2f}")
