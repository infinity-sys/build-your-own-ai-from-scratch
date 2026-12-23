# Episode 18 — Training on Egyptian Proverbs

Watch: https://youtu.be/LCL928UPxTk

Code for Episode 18 of **Build Your Own AI from Scratch** by Infinity Systems: checking the E17 exercise (`d = 16` vs `d = 32`), splitting `proverbs.txt` into 90% train / 10% validation, measuring honest loss with `estimate_loss()`, upgrading from manual SGD to `torch.optim.AdamW` with `torch.manual_seed(18)`, spotting overfitting on a small dataset, and saving/loading checkpoints with `torch.save(model.state_dict(), ...)`.

## Run the scripts

```bash
python ep18/check_e17.py
python ep18/train_proverbs.py
python ep18/load_and_generate.py
```

(Or `cd ep18` with `data/proverbs.txt` alongside.)

- `block.py` & `tiny_gpt.py`: `Block` and `TinyGPT` from Episodes 16–17 so `ep18/` is self-contained.
- `check_e17.py`: checks the E17 "your turn" (`d = 16` -> 7,515 parameters vs `d = 32` -> 27,291 parameters, ~3.6x, loss 0.62, sample `"the key to relief / whoever plants thorns wide / a borro"`).
- `train_proverbs.py`: trains a 2-block `TinyGPT` (`block_size = 8`, `d = 32`, `n_head = 4`, `n_layer = 2`, `B = 32`, `lr = 3e-3`, `max_steps = 800`, `seed = 18`) with `AdamW` on 706 train chars and evaluates on 79 unseen val chars via `estimate_loss()`. Train loss drops from 3.55 to 0.60 while validation loss hits its best 2.18 at step 100 before climbing to 3.62 (textbook overfitting). Saves `proverbs_gpt.pt` (~128.9 KB, 58 tensors) in ~4.8 s on CPU.
- `load_and_generate.py`: rebuilds a fresh `TinyGPT`, loads `proverbs_gpt.pt` with `torch.load(..., weights_only=True)` and `load_state_dict()`, switches to `model.eval()`, and generates proverb completions from `"the "`, `"whoever "`, and `"patience"` with zero retraining.

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build).
