# E13: Looking at More Than One Character: Context, Batches and a Tiny MLP

Watch: https://youtu.be/Fs_ZOxLnewA

Playlist: https://www.youtube.com/playlist?list=PLNEAUFhep8gE

## Setup

This episode needs PyTorch, as in E07 to E12. Run every script from inside this folder; they read the shared dataset at `../data/proverbs.txt`.

```
cd ep13
python check_e12.py
python windows.py
python mlp.py
python batch.py
python train_mlp.py
```

- `check_e12.py`: checks the E12 "your turn". The same 200-step loop as `train_emb.py`, but with `d = 10` instead of 2. The loss falls 6.30, 2.21, 2.14, 2.10 (steps 0, 50, 100, 200). 2.10 is closer to E11's 2.05 than to the d = 2 result 2.49. The start is 6.30, worse than d = 2's 3.69, because a random 10-by-27 grid plus random embeddings is a more uneven first guess.
- `windows.py`: a context window of `block_size = 3`. The training text has 706 letters, so it has 703 windows. The first window of the first proverb is `the` then a space. After the three letters `not`, the next letter is a space, all 8 times in the training text.
- `mlp.py`: look up three embeddings, join them into 30 numbers, pass them through a hidden layer of 32 with `tanh`, then a second table to 27 logits. For the context `not`, the shapes are (1, 3, 10), (1, 30), (1, 32) and (1, 27).
- `batch.py`: `get_batch` draws a handful of windows at random. With seed 27 and a demo batch of 4, the windows are ` ha` then n, `abi` then t, `fis` then h, and `u w` then a. The shapes are (4, 3) and (4,).
- `train_mlp.py`: the same model with `d = 10`, a hidden size of 32, batch size 32, and learning rate 1. Two hundred steps. We print the loss on the whole training set (not just the batch) at steps 0, 50, 100 and 200: 9.47, 2.68, 2.11, 1.65. 1.65 is better than E12's d = 10 result 2.10, because the model can now look at three letters, not one.

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build).
