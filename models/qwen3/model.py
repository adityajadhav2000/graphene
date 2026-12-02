import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Qwen3Config

class Qwen3RoPE(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.head_dim = config.head_dim  # 128 for Qwen3-0.6B
        self.theta = config.rope_theta   # 1_000_000.0 for Qwen3-0.6B

        # Compute inv_freq in float32 for numerical precision
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        
        # Precompute cos/sin cache up to max_position_embeddings
        t = torch.arange(config.max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)          # (max_pos, head_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)   # (max_pos, head_dim)

        # persistent=False avoids saving the large cache in state_dict checkpoints
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q, k, position_ids=None):
        # q: (bs, n_heads, seq_len, head_dim)
        # k: (bs, n_kv_heads, seq_len, head_dim)
        seq_len = q.size(2)

        if position_ids is None:
            cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
            sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0)
        else:
            # position_ids: (bs, seq_len) -> (bs, 1, seq_len, head_dim)
            cos = self.cos_cached[position_ids].unsqueeze(1)
            sin = self.sin_cached[position_ids].unsqueeze(1)

        # Cast back to input dtype (e.g., bfloat16) to avoid upcasting Q/K to fp32
        cos = cos.to(dtype=q.dtype)
        sin = sin.to(dtype=q.dtype)

        q_embed = (q * cos) + (self.rotate_half(q) * sin)
        k_embed = (k * cos) + (self.rotate_half(k) * sin)
        return q_embed, k_embed

class GroupedQueryAttention(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.rotary_emb = Qwen3RoPE(config)
        self.qkv = nn.Linear(config.hidden_size, (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim, bias=False)
        self.d_h = config.head_dim
        self.n_kv_heads = config.num_key_value_heads
        self.n_heads = config.num_attention_heads
        self.group_size = self.n_heads // self.n_kv_heads
        #QK-Norm, if gamma is static we can work with a single object of RMSNorm
        self.q_norm = RMSNorm(config, dim=config.head_dim)
        self.k_norm = RMSNorm(config, dim=config.head_dim)
        #Output projection
        self.o_proj = nn.Linear(config.num_attention_heads * config.head_dim, config.hidden_size, bias=False)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, mask=None):
        d_h = q.size(-1)
        attn_scores = q @ k.transpose(-2, -1) * (d_h** -0.5)  # Scale by sqrt(d_h)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        return attn_weights @ v

    def forward(self, x):
        bs, seq_len, _ = x.size()
        qkv = self.qkv(x) # Creating separate qkv creates a bandwidth bottleneck
        q, k, v = torch.split(qkv, [self.d_h * self.n_heads, self.d_h * self.n_kv_heads, self.d_h * self.n_kv_heads], dim=-1)
        q = q.view(bs, seq_len, self.n_heads, self.d_h).transpose(1, 2)  # (bs, n_heads, seq_len, d_h)
        k = k.view(bs, seq_len, self.n_kv_heads, self.d_h).transpose(1, 2)  # (bs, n_kv_heads, seq_len, d_h)
        v = v.view(bs, seq_len, self.n_kv_heads, self.d_h).transpose(1, 2)  # (bs, n_kv_heads, seq_len, d_h)

        #QK Norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        #Apply rope before the split
        q_rope, k_rope = self.rotary_emb(q, k)  # Apply RoPE to q and k

        #If we replicate kv heads, we are allocating full memory in VRAM(precious resource) and also wassting HBM B/W(precious resource)
        q = q_rope.view(bs, self.n_kv_heads, self.group_size, seq_len, self.d_h)  # (bs, n_kv_heads, seq_len, group_size, d_h)
        k = k_rope.unsqueeze(2)
        v = v.unsqueeze(2)

        causal_mask = torch.tril(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device)
        ).view(1, 1, 1, seq_len, seq_len)

        attn = GroupedQueryAttention.scaled_dot_product_attention(q, k, v, mask=causal_mask)  # (bs, n_kv_heads, seq_len, group_size, d_h)
        attn = attn.view(bs, self.n_heads, seq_len, self.d_h) #Convert back to original shape
        attn = attn.transpose(1,2).contiguous().view(bs, seq_len, self.n_heads * self.d_h)  # (bs, seq_len, n_heads * d_h)
        return self.o_proj(attn)

class RMSNorm(nn.Module):
    def __init__(self, config:Qwen3Config, dim:int):
        super().__init__()
        self.eps = config.rms_norm_eps
        self.gamma = nn.Parameter(torch.ones(dim)) # gamma is a learnable parameter of shape (hidden_size,)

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
        self.attn_norm = RMSNorm(config, dim=config.hidden_size)
        self.ffn = FFN(config)
        self.ffn_norm = RMSNorm(config, dim=config.hidden_size)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x

class Qwen3(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config, dim=config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits