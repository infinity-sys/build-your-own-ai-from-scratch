# Episode 20: a terminal chat with our trained proverb GPT
import torch
from proverb_model import complete, make_prompt, unknown_chars

print("Proverb GPT chat. Type the start of a proverb, or 'quit' to exit.")
print("Settings: temperature = 0.5, top_k = 3. Change them with  temp 0.8  or  topk 5")
temperature, top_k = 0.5, 3
seed = 20

while True:
    try:
        message = input("You: ")
    except EOFError:
        print()
        break
    message = message.strip()
    if message.lower() in ("quit", "exit"):
        print("Bot: goodbye!")
        break
    if not message:
        continue
    if message.lower().startswith("temp "):
        temperature = float(message.split()[1])
        print(f"Bot: temperature set to {temperature}")
        continue
    if message.lower().startswith("topk "):
        top_k = int(message.split()[1])
        print(f"Bot: top_k set to {top_k}")
        continue
    prompt = make_prompt(message)
    bad = unknown_chars(prompt)
    if bad:
        print(f"Bot: Unknown characters: {bad}")
        continue
    seed += 1
    torch.manual_seed(seed)
    reply = complete(prompt, temperature=temperature, top_k=top_k)
    print("Bot:", reply.strip())
