# Episode 20: how a chat app turns a user's message into a prompt
import torch
from proverb_model import complete, make_prompt, stoi

print("A modern chat model is trained on conversations with roles:")
chat = "User: What is the capital of France?\nAssistant:"
print(chat)
print()

message = "  Patience "
print("user typed:", repr(message))
prompt = make_prompt(message)
print("prompt:    ", repr(prompt))

torch.manual_seed(20)
print("reply:     ", complete(prompt).strip())
print()

question = "what is the capital of france?"
bad = sorted(set(c for c in question if c not in stoi))
print("question:  ", repr(question))
print("characters our model never saw:", bad)
