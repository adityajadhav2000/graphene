import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from graphene.generation import generate
from graphene.model_loader import load_model

model_id = "Qwen/Qwen3-0.6B"
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.bfloat16 if device != "cpu" else torch.float16

tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

prompts = [
    "My name is",
    "The capital of France is",
    "Once upon a time, in a land far away, there lived a",
]


max_new_tokens = 32
model = load_model(model_id, device=device, dtype=dtype)

inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
generated_tokens, metrics = generate(
    model, inputs,
    max_new_tokens=max_new_tokens,
    device=device,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
)

# Decode generated tokens
completions = tokenizer.batch_decode(
    generated_tokens,
    skip_special_tokens=True
)

for prompt, completion in zip(prompts, completions):
    print("PROMPT:", prompt)
    print("COMPLETION:", completion)
    print("-" * 50)

# Print metrics after all completions
metrics.report()