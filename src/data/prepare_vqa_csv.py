import argparse
import os
import random
import csv
from pathlib import Path

TUMOR_LABELS = ["glioma", "meningioma", "pituitary", "no tumor", "no_tumor", "no-tumor"]

QUESTION_TEMPLATES = {
    "type": [
        "What tumor type is visible?",
        "Which tumor subtype is present?",
        "Identify the tumor class."
    ],
    "presence": [
        "Is there evidence of a tumor?",
        "Does the scan show a tumor?",
        "Any tumor present?"
    ],
}

YESNO = ["yes", "no"]


def infer_label_from_path(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    for lbl in TUMOR_LABELS:
        for p in parts:
            if lbl.replace(" ", "").replace("-", "_") in p:
                return "no tumor" if "no" in lbl else lbl.replace("_", " ")
    return "unknown"


def make_pairs(image_root: Path, max_per_class: int | None = None, seed: int = 42):
    random.seed(seed)
    rows = []
    image_paths = [p for p in image_root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]

    # Group by class inferred from folder name
    by_class: dict[str, list[Path]] = {}
    for p in image_paths:
        cls = infer_label_from_path(p)
        by_class.setdefault(cls, []).append(p)

    for cls, paths in by_class.items():
        if max_per_class:
            random.shuffle(paths)
            paths = paths[:max_per_class]
        for p in paths:
            rel = p.relative_to(image_root).as_posix()

            # Q1: tumor type (4-way)
            q1 = random.choice(QUESTION_TEMPLATES["type"]) 
            a1 = cls if cls in {"glioma", "meningioma", "pituitary", "no tumor"} else "no tumor"
            rows.append({"image_path": rel, "question": q1, "answer": a1})

            # Q2: presence (yes/no)
            q2 = random.choice(QUESTION_TEMPLATES["presence"]) 
            a2 = "no" if a1 == "no tumor" else "yes"
            rows.append({"image_path": rel, "question": q2, "answer": a2})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_root", required=True, type=Path)
    ap.add_argument("--out_csv", required=True, type=Path)
    ap.add_argument("--max_per_class", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = make_pairs(args.image_root, args.max_per_class, args.seed)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "question", "answer"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Wrote {len(rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
