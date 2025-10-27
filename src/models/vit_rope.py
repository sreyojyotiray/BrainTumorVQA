import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Rotary Positional Embeddings
# -----------------------------
class RotaryEmbedding(nn.Module):
    """RoPE for attention Q/K. Implements the formulation from Su et al. (RoFormer).

    Args:
        dim: rotary dimension (<= head_dim). If None, use full head_dim.
        base: frequency base. 10000.0 is common; 1000000.0 used for long context.
    """

    def __init__(self, dim: Optional[int] = None, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        self.register_buffer("inv_freq", torch.tensor([]), persistent=False)
        self.cached_seq_len = 0
        self.register_buffer("cos_cached", torch.tensor([]), persistent=False)
        self.register_buffer("sin_cached", torch.tensor([]), persistent=False)

    def _build_cache(self, seqlen: int, device: torch.device, dtype: torch.dtype):
        if self.cached_seq_len >= seqlen and self.cos_cached.device == device and self.cos_cached.dtype == dtype:
            return
        dim = int(self.dim)
        t = torch.arange(seqlen, device=device, dtype=dtype)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, dim, 2, device=device, dtype=dtype) / dim)
        )
        freqs = torch.einsum("i,j->ij", t, inv_freq)  # [seqlen, dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [seqlen, dim]
        self.cos_cached = emb.cos().unsqueeze(0).unsqueeze(0)  # [1,1,seqlen,dim]
        self.sin_cached = emb.sin().unsqueeze(0).unsqueeze(0)
        self.cached_seq_len = seqlen

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cos,sin caches shaped to broadcast with x.
        x: [B, nH, T, D]
        """
        T = x.size(2)
        D = x.size(-1)
        rope_dim = D if self.dim is None else self.dim
        if self.dim is None:
            rope_dim = D
        self.dim = rope_dim
        self._build_cache(T, x.device, x.dtype)
        cos = self.cos_cached[..., :T, :rope_dim]
        sin = self.sin_cached[..., :T, :rope_dim]
        return cos, sin


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int):
    # q,k: [B, nH, T, D]
    q1, q2 = q[..., :rope_dim], q[..., rope_dim:]
    k1, k2 = k[..., :rope_dim], k[..., rope_dim:]

    # rotate half
    q1_reshaped = torch.stack((-q1[..., 1::2], q1[..., ::2]), dim=-1).reshape_as(q1)
    k1_reshaped = torch.stack((-k1[..., 1::2], k1[..., ::2]), dim=-1).reshape_as(k1)

    q1 = q1 * cos + q1_reshaped * sin
    k1 = k1 * cos + k1_reshaped * sin

    q = torch.cat([q1, q2], dim=-1)
    k = torch.cat([k1, k2], dim=-1)
    return q, k


# -----------------------------
# ViT Backbone with RoPE
# -----------------------------
@dataclass
class ViTRoPEConfig:
    image_size: int = 224
    patch_size: int = 16
    in_chans: int = 3
    embed_dim: int = 384
    depth: int = 8
    num_heads: int = 6
    mlp_ratio: float = 4.0
    attn_drop: float = 0.0
    drop: float = 0.0
    drop_path: float = 0.1
    use_abs_pos: bool = False  # we rely on RoPE
    rope_dim: Optional[int] = None  # if None, use full head_dim


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=384):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: [B, C, H, W]
        x = self.proj(x)  # [B, E, H/ps, W/ps]
        x = x.flatten(2).transpose(1, 2)  # [B, N, E]
        return x


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class AttentionRoPE(nn.Module):
    def __init__(self, dim, num_heads=6, attn_drop=0.0, proj_drop=0.0, rope_dim: Optional[int] = None):
        super().__init__()
        assert dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope_dim = rope_dim or self.head_dim
        self.rope = RotaryEmbedding(dim=self.rope_dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, nH, N, Hd]

        cos, sin = self.rope(q)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, self.rope_dim)

        attn = (q * self.scale) @ k.transpose(-2, -1)  # [B, nH, N, N]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v  # [B, nH, N, Hd]
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, attn_drop=0.0, drop=0.0, rope_dim: Optional[int] = None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = AttentionRoPE(dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop, rope_dim=rope_dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTRoPE(nn.Module):
    """Vision Transformer with Rotary Positional Embeddings on attention heads.

    Returns a tuple (cls_token, patch_tokens) for downstream fusion.
    """

    def __init__(self, cfg: ViTRoPEConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg.image_size, cfg.patch_size, cfg.in_chans, cfg.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.patch_embed.num_patches, cfg.embed_dim), requires_grad=cfg.use_abs_pos)
        self.pos_drop = nn.Dropout(cfg.drop)

        self.blocks = nn.ModuleList([
            Block(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, cfg.attn_drop, cfg.drop, rope_dim=cfg.rope_dim)
            for _ in range(cfg.depth)
        ])
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.pos_embed.requires_grad:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

    @property
    def embed_dim(self):
        return self.cfg.embed_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, C, H, W]
        B = x.size(0)
        x = self.patch_embed(x)  # [B, N, E]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls, x), dim=1)  # [B, 1+N, E]
        if self.pos_embed.requires_grad:
            x = x + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        cls_token, patch_tokens = x[:, 0], x[:, 1:]
        return cls_token, patch_tokens


if __name__ == "__main__":
    cfg = ViTRoPEConfig()
    model = ViTRoPE(cfg)
    dummy = torch.randn(2, 3, cfg.image_size, cfg.image_size)
    cls, patches = model(dummy)
    print(cls.shape, patches.shape)  # [2, E], [2, N, E]
