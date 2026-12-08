import torch
import torch.nn as nn
import torch.nn.functional as F

from graphene.models.qwen3.config import Qwen3Config


class Qwen3RotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.head_dim = config.head_dim
        self.theta = config.rope_theta

        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )

        t = torch.arange(config.max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q, k, position_ids=None):
        seq_len = q.size(2)

        if position_ids is None:
            cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)
            sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        else:
            cos = self.cos_cached[position_ids].unsqueeze(1)
            sin = self.sin_cached[position_ids].unsqueeze(1)

        cos = cos.to(dtype=q.dtype)
        sin = sin.to(dtype=q.dtype)

        q_embed = (q * cos) + (self.rotate_half(q) * sin)
        k_embed = (k * cos) + (self.rotate_half(k) * sin)
        return q_embed, k_embed


class Qwen3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x * self.weight * rms


class Qwen3Attention(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * config.head_dim, bias=False)
        self.d_h = config.head_dim
        self.n_kv_heads = config.num_key_value_heads
        self.n_heads = config.num_attention_heads
        self.group_size = self.n_heads // self.n_kv_heads
        self.q_norm = Qwen3RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size, bias=False)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, mask=None):
        d_h = q.size(-1)
        attn_scores = q @ k.transpose(-2, -1) * (d_h ** -0.5)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)
        return attn_weights @ v

    def forward(self, x, position_ids=None):
        bs, seq_len, _ = x.size()
        q = self.q_proj(x).view(bs, seq_len, self.n_heads, self.d_h).transpose(1, 2)
        k = self.k_proj(x).view(bs, seq_len, self.n_kv_heads, self.d_h).transpose(1, 2)
        v = self.v_proj(x).view(bs, seq_len, self.n_kv_heads, self.d_h).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q_rope, k_rope = self.rotary_emb(q, k, position_ids=position_ids)

        q = (
            q_rope.transpose(1, 2)
            .reshape(bs, seq_len, self.n_kv_heads, self.group_size, self.d_h)
            .permute(0, 2, 3, 1, 4)
        )
        k = k_rope.unsqueeze(2)
        v = v.unsqueeze(2)

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
            diagonal=1,
        ).view(1, 1, 1, seq_len, seq_len)

        attn = Qwen3Attention.scaled_dot_product_attention(q, k, v, mask=causal_mask)
        attn = (
            attn.permute(0, 3, 1, 2, 4)
            .contiguous()
            .reshape(bs, seq_len, self.n_heads * self.d_h)
        )
        return self.o_proj(attn)


class Qwen3MLP(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(h)


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.self_attn = Qwen3Attention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, position_ids=None):
        x = x + self.self_attn(self.input_layernorm(x), position_ids=position_ids)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, position_ids=None):
        x = self.embed_tokens(x)
        for layer in self.layers:
            x = layer(x, position_ids=position_ids)
        return self.norm(x)


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, x, position_ids=None):
        hidden_states = self.model(x, position_ids=position_ids)
        return self.lm_head(hidden_states)