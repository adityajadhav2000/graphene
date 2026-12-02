import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.qwen3_0_6B.model import Qwen3
from models.qwen3_0_6B.config import Qwen3Config

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = Qwen3(Qwen3Config).to(device)
model.eval()
print(f"Model loaded on {device} with {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters.")
print(f"Model Architecture: {model}")

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

prompts = ["My name is", "The capital of France is", "Once upon a time in a land far away, there lived a"]
inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)

with torch.inference_mode():
    outputs = model(inputs["input_ids"])

logits = outputs[0] if isinstance(outputs, tuple) else outputs
next_ids = torch.argmax(logits[:, -1, :], dim=-1)

for prompt, token_id in zip(prompts, next_ids):
    print("PROMPT:", prompt)
    print("NEXT TOKEN:", tokenizer.decode([token_id.item()], skip_special_tokens=True))
    print("-" * 50)

