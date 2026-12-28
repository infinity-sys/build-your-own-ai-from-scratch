# Episode 20 — A Simple Chat App: Talk to Your Own AI (Course Finale)

Code for Episode 20, the finale of **Build Your Own AI from Scratch** by Infinity Systems: checking the E19 exercise (`complete(prompt)` with temperature 0.5 and top-k 3), turning a user's message into a prompt, a terminal chat loop, a tiny web chat built with Gradio, and an honest look at the limits of our tiny proverb GPT.

## Run the scripts

```bash
cd ep20
ln -s ../data data          # check_e19.py and train_proverbs.py read data/proverbs.txt
python train_proverbs.py    # re-creates proverbs_gpt.pt from Episode 18 (about 5 s on CPU)
python check_e19.py
python prompt_format.py
python chat_cli.py          # terminal chat: type the start of a proverb, 'quit' to exit
python limits.py

pip install gradio          # or: uv pip install gradio
python chat_web.py          # web chat at http://127.0.0.1:7860
```

(Or put `data/proverbs.txt` inside `ep20/` instead of the symlink. `proverb_model.py` also looks for `data/proverbs.txt` and `proverbs_gpt.pt` next to itself.)

- `block.py` & `tiny_gpt.py`: `Block` and `TinyGPT` from Episodes 16–17 so `ep20/` is self-contained.
- `train_proverbs.py`: the Episode 18 training script. It saves `proverbs_gpt.pt`, the checkpoint that the chat apps load.
- `check_e19.py`: checks the E19 "your turn". `complete('patience ')` with seeds 19, 20 and 21 gives three different single-line answers: "patience is the key in his mother's eyes is a gazelle", "patience is the key in his closed does not keep you warm" and "patience is the key in his mother's eyeny sarivend in need is good for a dark day".
- `proverb_model.py`: loads the trained model and defines `complete()` (temperature, top-k, stop at the newline), `make_prompt()` (strip, lowercase, add a line break in front) and `unknown_chars()`.
- `prompt_format.py`: shows the `User:` / `Assistant:` role format of modern chat models, then turns `'  Patience '` into `'\npatience'`; with seed 20 the reply is "patience is the key to relief". A question mark is a character the model never saw.
- `chat_cli.py`: a terminal chat loop (`while True: input("You: ")`). Type the start of a proverb, `temp 0.8` or `topk 5` to change the settings, and `quit` to exit.
- `chat_web.py`: a web chat with `gr.ChatInterface`, with sliders for temperature and top-k and a few examples. Needs Gradio.
- `limits.py`: prints the model's size (27,291 parameters, 27 characters, 785 characters and 20 proverbs of training text, a context of 8 characters) and shows that general questions become proverb-like mashups.

Our real run is saved next to each script (`.txt`). Versions: Python 3.13, PyTorch 2.15.0 (CPU build), Gradio 6.34.0.
