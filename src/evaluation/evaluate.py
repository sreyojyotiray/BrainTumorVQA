import argparse
import pandas as pd
from tqdm import tqdm
from src.inference.predictor import VQAPredictor


def normalize_label(label: str) -> str:
    """
    Normalize labels for fair comparison:
    - lowercase
    - strip spaces
    - replace underscores with spaces
    """
    return str(label).strip().lower().replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to model checkpoint")
    ap.add_argument("--vqa_csv", required=True, help="CSV file with image_path, question, answer")
    ap.add_argument("--image_root", required=False, default="data/images/test",
                    help="Root directory of images (for relative paths in CSV)")
    ap.add_argument("--model_type", required=False, default="student", choices=["student", "teacher"],
                    help="Choose which model checkpoint type to load")
    args = ap.parse_args()

    # Load CSV
    df = pd.read_csv(args.vqa_csv)

    # Init predictor
    predictor = VQAPredictor(
        ckpt_path=args.ckpt,
        model_type=args.model_type,
        image_root=args.image_root
    )

    preds, confs = [], []

    # Loop over samples
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        out = predictor.predict(row["image_path"], row["question"])
        preds.append(out["answer"])
        confs.append(out["confidence"])

    # Normalize both ground truth and predictions
    gt_norm = [normalize_label(x) for x in df["answer"].values]
    pd_norm = [normalize_label(x) for x in preds]

    # Compute accuracy
    acc = sum([g == p for g, p in zip(gt_norm, pd_norm)]) / len(gt_norm)
    avg_conf = sum(confs) / len(confs)

    print(f"\n✅ Evaluation complete!")
    print(f"   Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"   Avg confidence: {avg_conf:.4f}")


if __name__ == "__main__":
    main()
