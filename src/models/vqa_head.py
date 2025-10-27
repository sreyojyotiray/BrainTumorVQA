import torch
import torch.nn as nn
import torch.nn.functional as F


class VQAHead(nn.Module):
    """Final classification / answer head.

    Supports:
      - fixed classification answers (tumor types, yes/no)
      - optional span start/end (for short free-text answers)
    """

    def __init__(self, dim_in: int, num_classes: int, use_span: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.use_span = use_span

        self.classifier = nn.Sequential(
            nn.LayerNorm(dim_in),
            nn.Linear(dim_in, dim_in),
            nn.GELU(),
            nn.Linear(dim_in, num_classes),
        )

        if use_span:
            self.span_start = nn.Linear(dim_in, 1)
            self.span_end = nn.Linear(dim_in, 1)

    def forward(self, fused_vec: torch.Tensor, txt_tokens=None):
        logits = self.classifier(fused_vec)  # [B, C]
        outputs = {"logits": logits}

        if self.use_span and txt_tokens is not None:
            # span prediction over tokens
            start_logits = self.span_start(txt_tokens).squeeze(-1)  # [B, L]
            end_logits = self.span_end(txt_tokens).squeeze(-1)      # [B, L]
            outputs.update({
                "start_logits": start_logits,
                "end_logits": end_logits,
            })
        return outputs


if __name__ == "__main__":
    head = VQAHead(dim_in=384, num_classes=4, use_span=True)
    fused = torch.randn(2, 384)
    txt_tokens = torch.randn(2, 32, 384)
    out = head(fused, txt_tokens)
    for k, v in out.items():
        print(k, v.shape)
