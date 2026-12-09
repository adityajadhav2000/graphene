import torch
from transformers import AutoModelForCausalLM

from graphene.models.qwen3.config import Qwen3Config
from graphene.models.qwen3.model import Qwen3ForCausalLM

def load_model(model_id: str, device: str = "cuda", dtype: torch.dtype = torch.float16):
    config = Qwen3Config()
    custom_model = Qwen3ForCausalLM(config=config).to(device=device, dtype=dtype)

    hf_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    #We are loading the hf model weights into our custom model.
    custom_model.load_state_dict(hf_model.state_dict(), strict=False)
    if config.tie_word_embeddings:
        custom_model.model.embed_tokens.weight = custom_model.lm_head.weight

    del hf_model
    if device == "cuda":
        torch.cuda.empty_cache()
    
    custom_model.eval()
    return custom_model