import torch
from graphene.metrics import Metrics

@torch.inference_mode()
def generate(model, input_ids, max_new_tokens=20, device="cuda"):
    generated_ids = input_ids["input_ids"].clone()
    attention_mask = input_ids["attention_mask"].clone()
    prompt_length = generated_ids.shape[1]
    metrics = Metrics(device=device, batch_size=generated_ids.shape[0])
    metrics.start()

    for _ in range(max_new_tokens):
        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        outputs = model(x=generated_ids, position_ids=position_ids)
        logits = outputs
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)
        attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)
        metrics.record_token()

    return generated_ids[:, prompt_length:], metrics