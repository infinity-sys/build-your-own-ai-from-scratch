# E12: Embeddings: Giving Each Character a Meaning Made of Numbers

Watch: https://youtu.be/QSHnuw8HRmM

Playlist: https://www.youtube.com/playlist?list=PLNEAUFhep8gE

## Setup

This episode needs PyTorch, as in E07 to E11. Run every script from inside this folder; they read the shared dataset at `../data/proverbs.txt`.

```
cd ep12
python check_e11.py
python lookup.py
python embed.py
python train_emb.py
python plot_emb.py
```

- `check_e11.py`: checks the E11 "your turn". Starting `W` at zeros gives a starting loss of 3.30, which is `log(27)`. After 200 steps the loss is 2.05, the same as the random start in E11. After t, the chance of a space is 0.28 and of h is 0.36, matching the counting model. The start is the same every time because zeros are not random.
- `lookup.py`: a tiny table `E` with 4 rows and 3 numbers. A one-hot vector for row 2, multiplied by `E`, gives exactly `E[2]`: −1.523, 0.382, −1.028. Lookup (using the id as a row number) is the same operation, with no giant one-hot vector.
- `embed.py`: `nn.Embedding(V, d)` with `V = 27` and `d = 2` is that table with a name. The shape is (27, 2). With seed 27, the letter t (id 20) starts at −0.824, −0.424. `emb(t)` returns the same two numbers.
- `train_emb.py`: look up each letter, then `logits = emb(xs) @ W`, with `W` of shape (2, 27). Two hundred steps of gradient descent, learning rate 5 (smaller than E11, because there are now two tables). The loss falls 3.69, 2.60, 2.52, 2.49 (steps 0, 50, 100, 200). 2.49 is worse than E11's 2.05: two numbers are a tight bottleneck, and the win is the picture.
- `plot_emb.py`: trains the same model, then prints both numbers for every character. In the 2D picture, o, u and space sit together; t sits near e, w and r; v is rare and flies out to the left. Close means similar roles in the text, not similar shapes.

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build).
