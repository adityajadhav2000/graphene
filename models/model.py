import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Qwen3Config

class InputEmbedding(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.embed = nn.Linear(config.vocab_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.embed(x)

class RoPE(nn.Module):
    pass

class GroupedQueryAttention(nn.Module):
    pass

class RMSNorm(nn.Module):
    def __init__(self, config:Qwen3Config):
        super().__init__()
        self.eps = config.rms_norm_eps
        self.gamma = nn.Parameter(torch.ones(config.hidden_size))

    def forward(self, x):
        rms = torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x * self.gamma * rms        

class FFN(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(h)

class TransformerBlock(nn.Module):
    def __init__(self, config:Qwen3Config):
        super().__init__()
        self.attn = GroupedQueryAttention(config)
        self.attn_norm = RMSNorm(config)
        self.ffn = FFN(config)
        self.ffn_norm = RMSNorm(config)

    def forward(self, x):
        x = self.attn(self.attn_norm(x))
        x = self.ffn(self.ffn_norm(x))
        return x