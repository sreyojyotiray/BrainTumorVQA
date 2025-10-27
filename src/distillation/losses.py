import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class DistillWeights:
    ce: float = 1.0       # cross-entropy on ground-truth
    kl: float = 1.0       # KL divergence on logits
    feat: float = 0.0     # MSE on intermediate fused vectors / features
    temperature: float = 2.0


class ClinKDLoss(nn.Module):
    """
    Knowledge Distillation Loss:
    - CE loss: student must match ground truth labels
    - KL loss: student must match teacher’s softened predictions
    - Feature MSE: student’s intermediate features should match teacher’s
    """

    def __init__(self, weights: DistillWeights):
        super().__init__()
        self.w = weights
        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()

    def forward(self, student_logits, teacher_logits, targets, student_feat=None, teacher_feat=None):
        losses = {}
        # CE loss (hard labels)
        losses["ce"] = self.ce(student_logits, targets) * self.w.ce

        # KL divergence (soft labels from teacher)
        T = self.w.temperature
        p_t = F.log_softmax(teacher_logits / T, dim=-1)
        p_s = F.log_softmax(student_logits / T, dim=-1)
        kl = F.kl_div(p_s, p_t.exp(), reduction="batchmean") * (T * T)
        losses["kl"] = kl * self.w.kl

        # Feature distillation (MSE)
        if student_feat is not None and teacher_feat is not None and self.w.feat > 0:
            if student_feat.size(-1) != teacher_feat.size(-1):
                d = min(student_feat.size(-1), teacher_feat.size(-1))
                s = student_feat[..., :d]
                t = teacher_feat[..., :d]
            else:
                s, t = student_feat, teacher_feat
            losses["feat"] = self.mse(s, t) * self.w.feat

        # Total loss
        total = sum(losses.values())
        losses["total"] = total
        return losses
