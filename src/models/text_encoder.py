from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


DEFAULT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"


class TextEncoder(nn.Module):
    """Wrapper over Bio-ClinicalBERT.

    Args:
        model_name: HF model id.
        proj_dim: if set, add a linear projection to this dim.
        freeze: if True, freeze all LM params (useful for student training).
        pool: one of {"cls", "mean"}.
    Returns:
        dict with keys:
          - pooled: [B, D] pooled text embedding (after projection if enabled)
          - last_hidden_state: [B, L, H] raw hidden states (no projection)
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        proj_dim: Optional[int] = None,
        freeze: bool = False,
        pool: str = "cls",
    ):
        super().__init__()
        self.model_name = model_name
        self.pool = pool
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.lm = AutoModel.from_pretrained(model_name)
        hidden = self.lm.config.hidden_size
        self.proj = nn.Linear(hidden, proj_dim) if proj_dim is not None else None
        if freeze:
            for p in self.lm.parameters():
                p.requires_grad = False

    @property
    def hidden_size(self) -> int:
        return self.lm.config.hidden_size if self.proj is None else self.proj.out_features

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        out = self.lm(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        last_hidden = out.last_hidden_state  # [B, L, H]
        if self.pool == "cls":
            pooled = last_hidden[:, 0]
        elif self.pool == "mean":
            # mean over valid tokens
            mask = attention_mask.unsqueeze(-1)  # [B, L, 1]
            summed = (last_hidden * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1)
            pooled = summed / denom
        else:
            raise ValueError(f"Unknown pool='{self.pool}'")

        if self.proj is not None:
            pooled = self.proj(pooled)

        return {
            "pooled": pooled,
            "last_hidden_state": last_hidden,
        }


if __name__ == "__main__":
    enc = TextEncoder(proj_dim=384, freeze=True)
    tok = enc.tokenizer(
        ["Is there a pituitary tumor?", "What type of tumor is visible?"],
        padding=True, truncation=True, return_tensors="pt"
    )
    out = enc(tok["input_ids"], tok["attention_mask"])
    print(out["pooled"].shape, out["last_hidden_state"].shape)
