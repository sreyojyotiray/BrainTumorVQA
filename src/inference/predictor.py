import os
import torch
from torchvision import transforms
from PIL import Image

from src.models.student import StudentVQAModel, StudentConfig
from src.models.teacher import TeacherVQAModel, TeacherConfig
from src.training.utils import load_model_ckpt

# Optional: reranker for demo usage
try:
    from src.inference.reranker import SemanticReranker
    HAS_RERANKER = True
except ImportError:
    HAS_RERANKER = False


DEFAULT_LABELS = [
    "glioma", "meningioma", "pituitary", "no tumor",
    "yes", "no", "not applicable"
]


class VQAPredictor:
    """
    Wrapper for running inference with Student/Teacher models.
    - Can be used for evaluation (accuracy on CSV)
    - Can optionally use SemanticReranker for demo app
    """

    def __init__(self, ckpt_path: str, model_type: str = "student",
                 device: str | None = None, labels: list[str] | None = None,
                 image_root: str | None = None, use_reranker: bool = False):

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_root = image_root
        self.labels = labels or DEFAULT_LABELS

        # Load model config
        if model_type == "student":
            cfg = StudentConfig()
            self.model = StudentVQAModel(cfg).to(self.device).eval()
        else:
            cfg = TeacherConfig()
            self.model = TeacherVQAModel(cfg).to(self.device).eval()

        # Load checkpoint (skips mismatched layers if needed)
        load_model_ckpt(self.model, ckpt_path, strict=False)

        # Tokenizer
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.text_model)

        # Image preprocessing
        self.tform = transforms.Compose([
            transforms.Resize((cfg.vit.image_size, cfg.vit.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Optional reranker
        self.use_reranker = use_reranker and HAS_RERANKER
        self.reranker = SemanticReranker() if self.use_reranker else None

    @torch.no_grad()
    def predict(self, image_path: str, question: str):
        """
        Run prediction on one image + question.
        Returns dict with answer, confidence, and candidates.
        """

        # Handle relative paths (from CSV)
        if self.image_root:
            full_path = os.path.join(self.image_root, image_path)
        else:
            full_path = image_path

        # Load image
        image = Image.open(full_path).convert("RGB")
        x = self.tform(image).unsqueeze(0).to(self.device)

        # Tokenize question
        tok = self.tokenizer(
            question,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt"
        ).to(self.device)

        # Forward pass
        out = self.model(x, tok["input_ids"], tok["attention_mask"])
        probs = torch.softmax(out["logits"], dim=-1).squeeze(0)

        # Top-1 prediction
        pred_id = probs.argmax().item()
        pred_label = self.labels[pred_id]
        pred_conf = float(probs[pred_id].item())

        result = {
            "answer": pred_label,
            "confidence": pred_conf,
            "candidates": [(self.labels[i], float(probs[i].item())) for i in range(len(self.labels))]
        }

        # If reranker is enabled, rerank top-k
        if self.use_reranker and self.reranker:
            topk = min(5, len(self.labels))
            vals, idx = probs.topk(topk)
            cand = [self.labels[i] for i in idx.tolist()]
            ranked = self.reranker.rerank(question, cand)
            sim_map = {c: (s + 1) / 2 for c, s in ranked}  # cosine [-1,1] → [0,1]
            final_scores = [(c, float(vals[j].item()) * sim_map.get(c, 1.0)) for j, c in enumerate(cand)]
            final_scores.sort(key=lambda x: x[1], reverse=True)
            result["reranked"] = final_scores
            result["answer"] = final_scores[0][0]
            result["confidence"] = final_scores[0][1]

        return result
