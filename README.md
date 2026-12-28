# Build Your Own AI from Scratch

The code for the Infinity Systems YouTube course **Build Your Own AI from Scratch**. Step by step, we build a tiny GPT-style chatbot trained on Egyptian proverbs (English translations). No AI or math knowledge is assumed: every term is defined the first time it appears, and every line of code is explained.

**Prerequisite: basic Python.** You need to be comfortable with variables, lists, dictionaries, `for` loops, `if`, and writing your own functions. The course does not teach Python. Episode 1 includes a short self-check program: if you can predict its output, you are ready.

Playlist: https://www.youtube.com/playlist?list=PLNEAUFhep8gE

Every episode has a folder (`ep01/`, `ep02`, …). Run each script from inside its episode folder; they read the shared dataset at `../data/proverbs.txt`.

## Setup

You need Python 3.11 or newer (the course uses **Python 3.13**). Episodes E01–E06 use only the Python standard library. From E07 we add PyTorch (`torch==2.15.0`, pinned in `requirements.txt`); later episodes add a few more packages there. See `ep07/README.md` for the PyTorch install notes (a CPU-only build is enough).

| Platform | Install Python |
|---|---|
| macOS | `brew install python@3.13` |
| Windows | python.org installer (tick "Add python.exe to PATH"), or `winget install Python.Python.3.13` |
| Linux: Ubuntu / Debian | `sudo apt install python3 python3-venv python3-pip` |
| Linux: Fedora | `sudo dnf install python3 python3-pip` |
| Linux: Arch | `sudo pacman -S python python-pip` |

Then, in the repository folder:

```
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # PyTorch, needed from E07
cd ep01
python self_check.py
python peek.py
```

`peek.py` should print 20 proverbs, 785 characters, and 27 different characters.

## Episodes

| Episode | Topic | Code | YouTube |
|---|---|---|---|
| E01 | What Is a Chatbot, Really? (Course Opener) | [`ep01/`](ep01/) | [Watch](https://youtu.be/ROJeZj4KZ_A) |
| E02 | Text Is Numbers: Characters and Vocabulary | [`ep02/`](ep02/) | [Watch](https://youtu.be/vdqmUaTTkyI) |
| E03 | Tokens: Words, Characters and Pieces of Words | [`ep03/`](ep03/) | [Watch](https://youtu.be/2uxIwAwefgo) |
| E04 | The Bigram Model: Counting What Comes Next | [`ep04/`](ep04/) | [Watch](https://youtu.be/ll-k7mSZOyo) |
| E05 | Chances, Not Counts: Probability and Sampling from Zero | [`ep05/`](ep05/) | [Watch](https://youtu.be/0uhrToAoSW0) |
| E06 | How Good Is Our Model? Measuring Surprise (Loss) | [`ep06/`](ep06/) | [Watch](https://youtu.be/XPSkio_ndTg) |
| E07 | Numbers in Grids: Vectors, Matrices and Tensors with PyTorch | [`ep07/`](ep07/) | [Watch](https://youtu.be/miOK7XCDDmE) |
| E08 | What Is a Neuron? A Tiny Network, Forward Pass | [`ep08/`](ep08/) | [Watch](https://youtu.be/nFMj24BjAXo) |
| E09 | Learning from Mistakes: Slopes and Gradient Descent | [`ep09/`](ep09/) | [Watch](https://youtu.be/WbsoLi2C2t4) |
| E10 | Backpropagation, Step by Step | [`ep10/`](ep10/) | [Watch](https://youtu.be/tqPqWpftLpU) |
| E11 | The Bigram Model as a Neural Network | [`ep11/`](ep11/) | [Watch](https://youtu.be/hu7fX6l58Mw) |
| E12 | Embeddings: Giving Each Character a Meaning Made of Numbers | [`ep12/`](ep12/) | [Watch](https://youtu.be/QSHnuw8HRmM) |
| E13 | Looking at More Than One Character: Context, Batches and a Tiny MLP | [`ep13/`](ep13/) | [Watch](https://youtu.be/Fs_ZOxLnewA) |
| E14 | Looking Back: Using Earlier Characters (Averaging) | [`ep14/`](ep14/) | [Watch](https://youtu.be/feBlM0cNy2c) |
| E15 | Self-Attention: Queries, Keys and Values | [`ep15/`](ep15/) | [Watch](https://youtu.be/deX7mJm9rsA) |
| E16 | The Transformer Block: Many Heads, Thinking, Shortcuts | [`ep16/`](ep16/) | [Watch](https://youtu.be/kUC6etgN7es) |
| E17 | Assembling Tiny GPT | [`ep17/`](ep17/) | [Watch](https://youtu.be/olcmyKbAwXM) |
| E18 | Training on Egyptian Proverbs | [`ep18/`](ep18/) | [Watch](https://youtu.be/LCL928UPxTk) |
| E19 | Sampling: Temperature, Top-k, Careful vs Creative | [`ep19/`](ep19/) | [Watch](https://youtu.be/3_5SSg3flDc) |
| E20 | A Simple Chat App: Talk to Your Own AI | [`ep20/`](ep20/) | scheduled |

## License

MIT, see LICENSE.
