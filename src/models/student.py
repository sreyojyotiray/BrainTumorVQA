from dataclasses import dataclass, field
import torch
import torch.nn as nn

from .vit_rope import ViTRoPEConfig, ViTRoPE
from .text_encoder import TextEncoder
from .fusion import MultimodalFusion, FusionConfig
from .vqa_head import VQAHead


@dataclass
class StudentConfig:
    # Vision
    vit: ViTRoPEConfig = field(default_factory=lambda: ViTRoPEConfig(
        image_size=224, patch_size=16, embed_dim=384,
        depth=6, num_heads=6, mlp_ratio=4.0, rope_dim=None
    ))
    # Text (usually frozen)
    text_model: str = "emilyalsentzer/Bio_ClinicalBERT"
    text_proj_dim: int = 384      # project down to 384
    text_freeze: bool = True
    text_pool: str = "cls"
    max_len: int = 64
    # Fusion
    fusion: FusionConfig = field(default_factory=lambda: FusionConfig(
        dim_img=384, dim_txt=768, dim_fused=384,   # <-- FIXED (txt=768)
        num_heads=6, cross_layers=2, proj_drop=0.1,
        attn_drop=0.0, use_gating=True
    ))
    # Head
    num_classes: int = 7
    use_span: bool = False


class StudentVQAModel(nn.Module):
    """Student: compact ViT + (optionally frozen) ClinicalBERT + lightweight fusion + head."""

    def __init__(self, cfg: StudentConfig):
        super().__init__()
        self.cfg = cfg
        # Vision
        self.vision = ViTRoPE(cfg.vit)
        # Text
        self.text = TextEncoder(
            model_name=cfg.text_model,
            proj_dim=cfg.text_proj_dim,
            freeze=cfg.text_freeze,
            pool=cfg.text_pool
        )
        # Fusion
        self.fusion = MultimodalFusion(cfg.fusion)
        # Head
        self.head = VQAHead(dim_in=cfg.fusion.dim_fused,
                            num_classes=cfg.num_classes,
                            use_span=cfg.use_span)

    @property
    def vision_dim(self) -> int:
        return self.cfg.vit.embed_dim

    @property
    def text_dim(self) -> int:
        return self.cfg.text_proj_dim

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        cls, patches = self.vision(images)
        text_out = self.text(input_ids=input_ids, attention_mask=attention_mask)
        txt_pooled = text_out["pooled"]
        txt_tokens = text_out["last_hidden_state"]

        fused_vec, img_tokens_out, txt_tokens_out = self.fusion(
            patches, txt_tokens, cls, txt_pooled
        )
        head_out = self.head(fused_vec, txt_tokens_out if self.cfg.use_span else None)

        # For distillation
        head_out.update({
            "img_cls": cls,
            "img_tokens": patches,
            "txt_tokens": txt_tokens,
            "fused_vec": fused_vec,
        })
        return head_out
