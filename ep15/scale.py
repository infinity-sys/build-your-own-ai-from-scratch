import torch

torch.manual_seed(15)
d = 16
q = torch.randn(8, d)
k = torch.randn(8, d)

raw = q @ k.T
scaled = raw * d**-0.5
print("spread of raw scores:   ", f"{raw.std().item():.2f}")
print("spread of scaled scores:", f"{scaled.std().item():.2f}")

w_raw = torch.softmax(raw[7], dim=0)
w_scaled = torch.softmax(scaled[7], dim=0)
print("weights, raw:   ", " ".join(f"{w:.2f}" for w in w_raw))
print("weights, scaled:", " ".join(f"{w:.2f}" for w in w_scaled))
