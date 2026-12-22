# E15: Self-Attention: Queries, Keys and Values

Watch: https://youtu.be/deX7mJm9rsA

Playlist: https://www.youtube.com/playlist?list=PLNEAUFhep8gE

## Setup

This episode needs PyTorch, as in E07 to E14. Run every script from inside this folder; the training scripts read the shared dataset at `../data/proverbs.txt`.

```
cd ep15
python check_e14.py
python qkv_toy.py
python scale.py
python head.py
python train_attn.py
```

- `check_e14.py`: checks the E14 "your turn". The same training as `train_avg.py`, but with `block_size = 16` instead of 8. Last letter only: 6.27, 2.19, 2.16, 2.13. With the average: 6.95, 2.21, 2.18, 2.04 (steps 0, 50, 100, 200). Looking twice as far barely helps (2.04 instead of 2.05): a longer average is blurrier, because every earlier letter counts the same.
- `qkv_toy.py`: attention by hand on the same four letters as E14 (t, h, e, space). Three small tables, picked by hand, turn each letter into a query (its question), a key (its label) and a value (what it hands over). `q @ k.T * d**-0.5` gives the scores, the mask writes `-inf` for the future, softmax turns each row into weights, and `wei @ v` mixes the values. The space gives 0.73 of its attention to e, and receives 4.09, 0.85.
- `scale.py`: why the scores are divided by the square root of the size. With 16 random numbers per query and key, the raw scores spread by 4.21 and softmax gives one letter 0.72 (four letters get 0.00). Divided by 4, the spread is 1.05 and every letter keeps a share.
- `head.py`: one attention head as a PyTorch module (`class Head`): `nn.Linear` layers for query, key and value, a triangle stored with `register_buffer`, and the same steps as by hand. Four letters with 10 numbers go in, four letters with 6 numbers come out. Untrained, the weights are almost equal.
- `train_attn.py`: the E14 model on the proverbs, once with the average and once with one attention head (`block_size = 8`, `d = 10`, `head_size = 10`, learning rate 2, batches of 32, 1000 steps). The average: 7.27, 2.22, 1.98, 1.92. Attention: 7.36, 2.16, 1.89, 1.81 (steps 0, 100, 500, 1000). With learning rate 5 the attention run diverges (the loss becomes nan), so this script uses 2 for both.

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build).
