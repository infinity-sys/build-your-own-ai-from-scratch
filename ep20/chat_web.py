# Episode 20: a tiny web chat app for our proverb GPT, built with Gradio
import torch
import gradio as gr
from proverb_model import complete, make_prompt, unknown_chars

seed = 20

def chat(message, history, temperature, top_k):
    global seed
    prompt = make_prompt(message)
    bad = unknown_chars(prompt)
    if bad:
        return f"Unknown characters: {bad}"
    seed += 1
    torch.manual_seed(seed)
    reply = complete(prompt, temperature=temperature, top_k=int(top_k))
    return reply.strip()

demo = gr.ChatInterface(
    fn=chat,
    title="Proverb GPT: talk to your own AI",
    description="Type the start of a proverb, e.g. 'a penny'.",
    additional_inputs=[
        gr.Slider(0.1, 1.5, value=0.5, step=0.1, label="Temperature"),
        gr.Slider(1, 10, value=3, step=1, label="Top-k"),
    ],
    examples=[["a penny", 0.5, 3], ["the house", 0.5, 3], ["patience", 0.8, 5]],
)

if __name__ == "__main__":
    demo.launch()
