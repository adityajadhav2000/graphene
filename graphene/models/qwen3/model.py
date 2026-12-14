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
        bs, _, seq_len, _ = q.size()

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=q.device).unsqueeze(0).expand(bs, -1)
        elif position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0).expand(bs, -1)
        
        cos = self.cos_cached[position_ids].unsqueeze(1).to(dtype=q.dtype)
        sin = self.sin_cached[position_ids].unsqueeze(1).to(dtype=q.dtype)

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
        self.use_cache = config.use_cache
        self.register_buffer("k_cache", torch.empty(4, config.num_key_value_heads, 2048, config.head_dim), persistent=False)
        self.register_buffer("v_cache", torch.empty(4, config.num_key_value_heads, 2048, config.head_dim), persistent=False)
        self.cache_pos = 0
    
    @staticmethod
    def scaled_dot_product_attention(q, k, v, mask=None):
        d_h = q.size(-1)
        attn_scores = q @ k.transpose(-2, -1) * (d_h ** -0.5)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)
        return attn_weights @ v

    def reset_cache(self):
        self.cache_pos = 0

    def forward(self, x, position_ids=None, attention_mask=None):
        bs, seq_len, _ = x.size()
        start_pos = self.cache_pos if self.use_cache else 0
        end_pos = start_pos + seq_len

        if position_ids is None:
            position_ids = torch.arange(start_pos, end_pos, device=x.device).unsqueeze(0).expand(bs, -1)

        q = self.q_proj(x).view(bs, seq_len, self.n_heads, self.d_h).transpose(1, 2)
        k = self.k_proj(x).view(bs, seq_len, self.n_kv_heads, self.d_h).transpose(1, 2)
        v = self.v_proj(x).view(bs, seq_len, self.n_kv_heads, self.d_h).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q_rope, k_rope = self.rotary_emb(q, k, position_ids=position_ids)

        if self.use_cache:
            self.k_cache[:bs, :, start_pos:end_pos, :] = k_rope
            self.v_cache[:bs, :, start_pos:end_pos, :] = v
            self.cache_pos = end_pos
            k_all = self.k_cache[:bs, :, :end_pos, :]
            v_all = self.v_cache[:bs, :, :end_pos, :]
        else:
            k_all = k_rope
            v_all = v

        kv_len = k_all.size(2)
        q = (
            q_rope.transpose(1, 2)
            .reshape(bs, seq_len, self.n_kv_heads, self.group_size, self.d_h)
            .permute(0, 2, 3, 1, 4)
        )
        k = k_all.unsqueeze(2)
        v = v_all.unsqueeze(2)

        
        q_idx = torch.arange(start_pos, end_pos, device=x.device).unsqueeze(1)
        k_idx = torch.arange(0, kv_len, device=x.device).unsqueeze(0)
        causal_mask = (k_idx > q_idx).view(1, 1, 1, seq_len, kv_len)

        if attention_mask is not None:
            pad_keys = ~attention_mask.bool().view(bs, 1, 1, 1, kv_len)
            own_key = (k_idx == q_idx).view(1, 1, 1, seq_len, kv_len)
            causal_mask = causal_mask | (pad_keys & ~own_key)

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

    def forward(self, x, position_ids=None, attention_mask=None):
        x = x + self.self_attn(self.input_layernorm(x), position_ids=position_ids, attention_mask=attention_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def reset_cache(self):
        for layer in self.layers:
            layer.self_attn.reset_cache()

    def forward(self, x, position_ids=None, attention_mask=None):
        x = self.embed_tokens(x)
        for layer in self.layers:
            x = layer(x, position_ids=position_ids, attention_mask=attention_mask)
        return self.norm(x)


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
    
    def reset_cache(self):
        self.model.reset_cache()

    def forward(self, x, position_ids=None, attention_mask=None):
        hidden_states = self.model(x, position_ids=position_ids, attention_mask=attention_mask)
        return self.lm_head(hidden_states)