import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel


class SemanticReranker:
    """
    Uses Bio-ClinicalBERT to re-rank candidate answers
    based on semantic similarity to the question.
    """

    def __init__(self, model_name: str = "emilyalsentzer/Bio_ClinicalBERT", device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.lm = AutoModel.from_pretrained(model_name).to(self.device)
        self.lm.eval()

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        """Encode text into embeddings (normalized CLS)."""
        tok = self.tok(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        out = self.lm(**tok, return_dict=True).last_hidden_state[:, 0]  # CLS embedding
        out = F.normalize(out, dim=-1)
        return out

    @torch.no_grad()
    def rerank(self, query: str, candidates: list[str]) -> list[tuple[str, float]]:
        """Return candidates sorted by similarity with query."""
        q = self.encode([query])
        c = self.encode(candidates)
        sims = (q @ c.T).squeeze(0).tolist()
        ranked = sorted(zip(candidates, sims), key=lambda x: x[1], reverse=True)
        return ranked
