import torch
from graphene.metrics import Metrics

def _run_prefill(model, input_ids, attention_mask):
    position_ids = (attention_mask.long().cumsum(-1)-1).clamp(min=0)
    logits = model(x=input_ids, position_ids=position_ids)
    first_token = torch.argmax(logits[:,-1,:], dim=-1, keepdim=True)
    updated_mask = torch.cat([attention_mask, torch.ones_like(first_token)], dim=-1)
    return updated_mask, first_token

def _run_decode(model, attention_mask, next_token):
    position_ids = (attention_mask.long().cumsum(-1)-1).clamp(min=0)[:, -1:]
    logits = model(x=next_token, position_ids=position_ids)
    step_next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    updated_mask = torch.cat([attention_mask, torch.ones_like(step_next_token)], dim=-1)
    return updated_mask, step_next_token

@torch.inference_mode()
def generate(model, input_ids, max_new_tokens=20, device="cuda", eos_token_id=None, pad_token_id=None):
    #We clone the input_ids and attn mask since we want to add to them without modifying the original input. 
    prompt_ids = input_ids["input_ids"].clone()
    attention_mask = input_ids["attention_mask"].clone()
    B = prompt_ids.shape[0] #Max prompt length in the batch
    metrics = Metrics(device=device, batch_size=B)

    eos_ids = None
    pad_id = pad_token_id

    if eos_token_id is not None:
        #You can have multiple eos tokens
        eos_list = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
        eos_ids = torch.tensor(eos_list, device=device)
        if pad_id is None:
            pad_id = eos_ids[0]
    if pad_id is None:
        pad_id = 0

    out = torch.full((B, max_new_tokens), pad_id, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    def _emit(t, token):
        nonlocal finished
        token = torch.where(finished.unsqueeze(1), torch.full_like(token, pad_id), token)
        out[:, t] = token[:, 0]
        live = int((~finished).sum())
        if eos_ids is not None:
            finished = finished | torch.isin(token[:, 0], eos_ids)
        metrics.record_token(live)
        return token

    metrics.start()
    #Prefill on the prompt
    attention_mask, next_token = _run_prefill(model, prompt_ids, attention_mask)
    next_token = _emit(0, next_token)
    steps = 1

    for t in range(1, max_new_tokens):
        if eos_ids is not None and finished.all():
            break
        attention_mask, next_token = _run_decode(model, attention_mask, next_token)
        next_token = _emit(t, next_token)
        steps =  t+1

    return out[:, :steps], metrics