# Episode 19 — Sampling: Temperature, Top-k, Careful vs Creative

Watch: https://youtu.be/3_5SSg3flDc

Code for Episode 19 of **Build Your Own AI from Scratch** by Infinity Systems: checking the E18 exercise (`d = 32` vs `d = 16`), seeing why the same prompt gives different answers (logits, softmax and `torch.multinomial` as a wheel of fortune), using temperature as a boldness dial (`logits / temperature`), adding top-k filtering (`torch.topk` + `masked_fill(-inf)`), and looking at greedy decoding, repetition, and stopping at the newline that ends each proverb.

## Run the scripts

```bash
cd ep19
ln -s ../data data          # the scripts read data/proverbs.txt
python train_proverbs.py    # re-creates proverbs_gpt.pt from Episode 18 (about 5 s on CPU)
python check_e18.py
python same_prompt.py
python temperature.py
python topk.py
python stop_and_repeat.py
```

(Or put `data/proverbs.txt` inside `ep19/` instead of the symlink.)

- `block.py` & `tiny_gpt.py`: `Block` and `TinyGPT` from Episodes 16–17 so `ep19/` is self-contained.
- `train_proverbs.py`: the Episode 18 training script. It saves `proverbs_gpt.pt` (the checkpoint that every sampling script loads).
- `check_e18.py`: checks the E18 "your turn" (`d = 32`: 27,291 parameters, train 0.60, final val 3.62; `d = 16`: 7,515 parameters, train 1.09, best val 2.18 at step 400, final val 2.76). The smaller model overfits less.
- `same_prompt.py`: prints the next-letter probabilities after `"the h"` (`'o'` 0.499, `'e'` 0.260, `'a'` 0.227), then three runs from `"patience "` with different seeds (different mashups) and with the same seed 19 (identical runs).
- `temperature.py`: a table of next-letter probabilities at T = 0.5, 1.0 and 1.5, and side-by-side samples at T = 0.3, 0.7, 1.0 and 1.5. Low temperature is careful, high temperature is creative but risky.
- `topk.py`: `torch.topk` keeps the 3 best letters and `masked_fill(-inf)` gives the rest probability 0. At T = 1.5, rare picks (letters the model gave less than 5% chance) per 60 letters drop from 7.77 (no top-k) to 4.94 (top-k 5) and 3.15 (top-k 3).
- `stop_and_repeat.py`: greedy decoding (`logits.argmax`) gets stuck repeating the same line, and `stop_at_newline` ends generation at the line break so each sample is one proverb.

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build).
