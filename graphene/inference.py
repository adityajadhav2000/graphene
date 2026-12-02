import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from models.qwen3 import Qwen3Config, Qwen3ForCausalLM

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model_id = "Qwen/Qwen3-0.6B"
dtype = torch.bfloat16 if device != "cpu" else torch.float32

config = Qwen3Config()
model = Qwen3ForCausalLM(config).to(device=device, dtype=dtype)

hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
missing, unexpected = model.load_state_dict(hf_model.state_dict(), strict=False)
if getattr(config, "tie_word_embeddings", False):
    model.lm_head.weight = model.model.embed_tokens.weight

del hf_model
if device == "cuda":
    torch.cuda.empty_cache()

model.eval()
print(f"Missing keys: {missing} | Unexpected keys: {unexpected}")
print(f"Model loaded on {device} with {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters.")
print(f"Model Architecture: {model}")

tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

prompts = ["My name is", "The capital of France is", "Once upon a time in a land far away, there lived a"]
inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)

max_new_tokens = 20
generated_ids = inputs["input_ids"].clone()
attention_mask = inputs["attention_mask"].clone()

with torch.inference_mode():
    for _ in range(max_new_tokens):
        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        outputs = model(generated_ids, position_ids=position_ids)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(next_token, dtype=attention_mask.dtype)],
            dim=-1,
        )

prompt_len = inputs["input_ids"].shape[1]
for prompt, seq in zip(prompts, generated_ids):
    completion = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
    print("PROMPT:", prompt)
    print("COMPLETION:", completion)
    print("-" * 50)