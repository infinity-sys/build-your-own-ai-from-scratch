# Episode 20: honest limits of our tiny proverb GPT
import torch
from proverb_model import complete, make_prompt, model, chars, block_size, text

n_params = sum(p.numel() for p in model.parameters())
print(f"parameters:        {n_params:,}")
print(f"vocabulary:        {len(chars)} characters: {''.join(chars)!r}")
print(f"training text:     {len(text)} characters, {len(text.splitlines())} proverbs")
print(f"context window:    the last {block_size} characters")
print()

print("General questions (the model can only continue text like a proverb):")
for seed, q in zip((20, 21, 22), ("what is the capital of france", "hello how are you", "tell me a story")):
    torch.manual_seed(seed)
    print(f"  You: {q}")
    print(f"  Bot: {complete(make_prompt(q)).strip()}")
print()

print("Same start 'patience', three seeds, temperature = 0.5, top_k = 3:")
for seed in (19, 20, 21):
    torch.manual_seed(seed)
    print(f"  seed {seed}: {complete(chr(10) + 'patience').strip()}")
