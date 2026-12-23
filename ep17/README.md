# Episode 17 — Assembling Tiny GPT

Watch: https://youtu.be/olcmyKbAwXM

Code for Episode 17 of **Build Your Own AI from Scratch** by Infinity Systems: stacking transformer blocks into `class TinyGPT(nn.Module)`, tracing every tensor shape in a forward pass, counting every parameter by part, writing `generate()`, and training a 2-block Tiny GPT on our Egyptian proverbs.

## Run the scripts

```bash
cd ep17
python check_e16.py
python tiny_gpt.py
python train_gpt.py
```

- `block.py`: `Head`, `MultiHeadAttention`, `FeedForward`, and `Block` from Episode 16 (imported by `check_e16.py` and `tiny_gpt.py`).
- `check_e16.py`: checks the E16 "your turn" (`n_head = 4` vs `n_head = 1` in the one-block model). Both have the exact same 4,283 parameters; 4 small heads reach loss 1.30 (3.41, 2.36, 1.83, 1.30) while 1 big head reaches 1.37 (3.41, 2.37, 1.79, 1.37).
- `tiny_gpt.py`: `class TinyGPT(nn.Module)` with token and position embeddings, `nn.Sequential` stacking `n_layer` blocks, final `LayerNorm`, output `Linear`, `forward()`, and `generate()` (`@torch.no_grad()`, crop to `block_size`, last-position logits, `softmax`, `torch.multinomial`, `torch.cat`). Run on its own, it traces shapes `(2, 8)` -> `(2, 8, 16)` -> `(2, 8, 16)` -> `(2, 8, 27)` and counts all 7,515 parameters (tok 432, pos 128, 2 blocks 6,464, ln 32, out 459).
- `train_gpt.py`: trains a 2-block `TinyGPT` (`block_size = 8`, `d = 16`, `n_head = 4`, `n_layer = 2`, `lr = 0.5`, `B = 32`, 1000 steps) on `data/proverbs.txt`, printing a 60-character sample before training (random gibberish) and after training (loss 3.46 -> 2.33 -> 1.70 -> 1.12; English-like words and spaces emerge).

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build).
