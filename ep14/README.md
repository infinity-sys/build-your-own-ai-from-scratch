# E14: Looking Back: Using Earlier Characters (Averaging)

Watch: https://youtu.be/feBlM0cNy2c

Playlist: https://www.youtube.com/playlist?list=PLNEAUFhep8gE

## Setup

This episode needs PyTorch, as in E07 to E13. Run every script from inside this folder; they read the shared dataset at `../data/proverbs.txt`.

```
cd ep14
python check_e13.py
python avg_loop.py
python avg_matrix.py
python avg_softmax.py
python train_avg.py
```

- `check_e13.py`: checks the E13 "your turn". The same training as `train_mlp.py`, but with a hidden layer of `H = 64` instead of 32. The loss falls 17.27, 3.77, 2.65, 1.63 (steps 0, 50, 100, 200). 1.63 is only a little lower than 1.65. The start is much worse than 9.47 because a wider hidden layer has more random knobs.
- `avg_loop.py`: four letters (t, h, e, space) with two made-up numbers each. For every position, the average of all letters so far, never later ones. The last average is 2.50, 3.00: (1 + 3 + 5 + 1) / 4 = 2.5.
- `avg_matrix.py`: the same averages with one multiplication. `torch.tril` makes a lower triangle of ones; dividing each row by its sum gives the weights 1, 1/2, 1/3, 1/4; `wei @ x` gives every average at once. It prints `same as the loop: True`.
- `avg_softmax.py`: the same weights a third way. Scores start at 0, `masked_fill` writes `-inf` for the future, and `softmax` turns equal scores into equal shares and `-inf` into 0. It prints `same as the matrix: True`. Later, the scores will be learned: that is self-attention (E15).
- `train_avg.py`: a small model on the proverbs with `block_size = 8`, `d = 10`, learning rate 5, batches of 32, 200 steps. Each letter is joined with the average of its past (or with zeros, when the average is switched off), and one table gives 27 logits. Last letter only: 6.26, 2.35, 2.19, 2.17. With the average: 7.27, 2.26, 2.16, 2.05. Looking back helps, but an average forgets the order of letters, and every earlier letter counts the same.

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build).
