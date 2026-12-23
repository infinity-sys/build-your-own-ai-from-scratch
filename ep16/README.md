# E16: The Transformer Block: Many Heads, Thinking, Shortcuts

Watch: https://youtu.be/kUC6etgN7es

Playlist: https://www.youtube.com/playlist?list=PLNEAUFhep8gE

## Setup

This episode needs PyTorch, as in E07 to E15. Run every script from inside this folder; the training scripts read the shared dataset at `../data/proverbs.txt`, and `train_block.py` imports its classes from `block.py` in the same folder.

```
cd ep16
python check_e15.py
python positions.py
python block.py
python train_block.py
```

- `check_e15.py`: checks the E15 "your turn". The same training as `train_attn.py`, but with `head_size = 2` instead of 10. The average: 7.27, 2.22, 1.98, 1.92. Attention: 6.09, 2.22, 1.99, 1.98 (steps 0, 100, 500, 1000). One head with only two numbers per question, label and value is worse than the average.
- `positions.py`: position embeddings. A tiny alphabet (n, o, t), a letter table and a position table (`nn.Embedding`). Without positions, the n at the start of "not" and the n at the end of "ton" have the same numbers (`same? True`); with the position numbers added, they differ (`same? False`).
- `block.py`: the classes `Head`, `MultiHeadAttention` (several small heads side by side, joined with `torch.cat`, then a projection), `FeedForward` (16 to 64 numbers, ReLU, back to 16) and `Block` (`x = x + sa(ln1(x))`, `x = x + ffwd(ln2(x))`). Run on its own, it shows that one head gives (1, 8, 4), four heads give (1, 8, 16), a block keeps the shape (1, 8, 16), layer norm turns a row with mean 1.72 and spread 3.91 into mean 0.00 and spread 1.03, and one block has 3232 numbers to learn.
- `train_block.py`: one head versus a tiny transformer (letter and position embeddings, one block, a final layer norm and a linear layer) on the proverbs, with `block_size = 8`, `d = 16`, `n_head = 4`, learning rate 0.5, batches of 32 and 1000 steps. One head (2091 numbers): 3.39, 2.23, 1.87, 1.73. Transformer block (4283 numbers): 3.41, 2.36, 1.83, 1.30 (steps 0, 100, 500, 1000). The dataset is very small, so part of this progress is memorisation; we measure on unseen text later in the course.

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build).
