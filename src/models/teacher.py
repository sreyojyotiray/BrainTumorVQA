from dataclasses import dataclass, field
import torch
import torch.nn as nn

from .vit_rope import ViTRoPEConfig, ViTRoPE
from .text_encoder import TextEncoder
from .fusion import MultimodalFusion, FusionConfig
from .vqa_head import VQAHead


@dataclass
class TeacherConfig:
    # Vision
    vit: ViTRoPEConfig = field(default_factory=lambda: ViTRoPEConfig(
        image_size=224, patch_size=16, embed_dim=768,
        depth=12, num_heads=12, mlp_ratio=4.0, rope_dim=None
    ))
    # Text
    text_model: str = "emilyalsentzer/Bio_ClinicalBERT"
    text_proj_dim: int = 768
    text_freeze: bool = False
    text_pool: str = "cls"
    max_len: int = 64
    # Fusion
    fusion: FusionConfig = field(default_factory=lambda: FusionConfig(
        dim_img=768, dim_txt=768, dim_fused=768,
        num_heads=12, cross_layers=2, proj_drop=0.1,
        attn_drop=0.0, use_gating=True
    ))
    # Head
    num_classes: int = 7
    use_span: bool = False


class TeacherVQAModel(nn.Module):
    """Teacher: Larger ViT + ClinicalBERT + Fusion + VQA head."""

    def __init__(self, cfg: TeacherConfig):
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
        # Vision
        cls, patches = self.vision(images)
        # Text
        text_out = self.text(input_ids=input_ids, attention_mask=attention_mask)
        txt_pooled = text_out["pooled"]
        txt_tokens = text_out["last_hidden_state"]

        # Fusion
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
