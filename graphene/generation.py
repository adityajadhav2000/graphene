import torch
from graphene.metrics import Metrics


def _run_prefill(model, input_ids, attention_mask):
    position_ids = (attention_mask.long().cumsum(-1)-1).clamp(min=0)
    logits = model(x=input_ids, position_ids=position_ids)
    first_token = torch.argmax(logits[:,-1,:], dim=-1, keepdim=True)

    generated_ids = torch.cat([input_ids, first_token], dim=-1)
    updated_mask = torch.cat([attention_mask, torch.ones_like(first_token)], dim=-1)
    return generated_ids, updated_mask, first_token

def _run_decode(model, generated_ids, attention_mask, next_token):
    position_ids = (attention_mask.long().cumsum(-1)-1).clamp(min=0)[:, -1:]
    logits = model(x=next_token, position_ids=position_ids)
    step_next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

    updated_ids = torch.cat([generated_ids, step_next_token], dim=-1)
    updated_mask = torch.cat([attention_mask, torch.ones_like(step_next_token)], dim=-1)
    return updated_ids, updated_mask, step_next_token

@torch.inference_mode()
def generate(model, input_ids, max_new_tokens=20, device="cuda"):
    #We clone the input_ids and attn mask since we want to add to them without modifying the original input. 
    prompt_ids = input_ids["input_ids"].clone()
    prompt_attention_mask = input_ids["attention_mask"].clone()
    prompt_length = prompt_ids.shape[1]
    metrics = Metrics(device=device, batch_size=prompt_ids.shape[0])

    metrics.start()
    #Prefill on the prompt
    generated_ids, attention_mask, next_token = _run_prefill(model, prompt_ids, prompt_attention_mask)
    metrics.record_token()
    
    for _ in range(max_new_tokens-1):
        generated_ids, attention_mask, next_token = _run_decode(model, generated_ids, attention_mask, next_token)
        metrics.record_token()

    return generated_ids[:, prompt_length:], metrics