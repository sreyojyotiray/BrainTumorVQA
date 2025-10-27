from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class FusionConfig:
    dim_img: int = 768      # Vision encoder output dim
    dim_txt: int = 768      # Text encoder token dim (BERT always outputs 768)
    dim_fused: int = 768    # Fused hidden dim (768 for teacher, 384 for student)
    num_heads: int = 12
    cross_layers: int = 2
    proj_drop: float = 0.1
    attn_drop: float = 0.0
    use_gating: bool = True


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim_q, dim_kv, num_heads, proj_drop=0.1, attn_drop=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim_q)
        self.norm_kv = nn.LayerNorm(dim_kv)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim_q,
            num_heads=num_heads,
            dropout=attn_drop,
            batch_first=True
        )
        self.proj = nn.Linear(dim_q, dim_q)
        self.drop = nn.Dropout(proj_drop)

    def forward(self, q, kv):
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.attn(qn, kvn, kvn)
        out = self.proj(out)
        return q + self.drop(out)


class MultimodalFusion(nn.Module):
    """
    Cross-attention fusion between image and text embeddings.

    - txt_tokens (sequence) are always 768 → projected to fused dim
    - txt_pooled is already the right dimension:
        - Teacher: 768 (fused dim = 768)
        - Student: 384 (fused dim = 384, after TextEncoder projection)
    """

    def __init__(self, cfg: FusionConfig):
        super().__init__()
        self.cfg = cfg

        # Project features into fused space
        self.img_proj = nn.Linear(cfg.dim_img, cfg.dim_fused)   # ViT → fused
        self.txt_proj = nn.Linear(768, cfg.dim_fused)           # BERT tokens → fused

        # Cross-attention blocks
        self.cross_blocks = nn.ModuleList([
            CrossAttentionBlock(
                cfg.dim_fused, cfg.dim_fused, cfg.num_heads,
                proj_drop=cfg.proj_drop, attn_drop=cfg.attn_drop
            )
            for _ in range(cfg.cross_layers)
        ])

        # Optional gating
        if cfg.use_gating:
            self.gate = nn.Parameter(torch.zeros(1, cfg.dim_fused))
        else:
            self.gate = None

    def forward(self, img_tokens, txt_tokens, img_cls, txt_pooled):
        # Project into fused space
        img = self.img_proj(img_tokens)
        txt = self.txt_proj(txt_tokens)

        # Apply cross-attention
        for blk in self.cross_blocks:
            img = blk(img, txt)
            txt = blk(txt, img)

        # Fuse pooled representations
        fused = img_cls + txt_pooled   # ✅ safe: teacher=768, student=384
        if self.gate is not None:
            fused = fused + self.gate * (img.mean(1) + txt.mean(1))

        return fused, img, txt
