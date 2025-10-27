import sys, os
import argparse
import streamlit as st
import tempfile
from PIL import Image

# ✅ Ensure project root is in sys.path so "src" can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.inference.predictor import VQAPredictor


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ckpt", required=True, help="Path to model checkpoint")
    parser.add_argument("--model_type", default="student", choices=["student", "teacher"],
                        help="Which model checkpoint to load")
    return parser.parse_known_args()


# Parse CLI args only once
if "_parsed" not in st.session_state:
    args, _ = parse_args()
    st.session_state["_ckpt"] = args.ckpt
    st.session_state["_model_type"] = args.model_type
    st.session_state["_parsed"] = True

st.set_page_config(page_title="ClinKD Brain Tumor VQA", layout="centered")
st.title("🧠 ClinKD – Brain Tumor VQA (Research Prototype)")
st.info("⚠️ Research prototype only. Not for clinical use.")

# Load predictor into session
if "_pred" not in st.session_state:
    st.session_state["_pred"] = VQAPredictor(
        st.session_state["_ckpt"],
        model_type=st.session_state["_model_type"]
    )

# UI: Upload + Question
uploaded = st.file_uploader("Upload a brain MRI slice (PNG/JPG)", type=["png", "jpg", "jpeg"])
question = st.text_input("Ask a clinical question", value="What tumor type is visible?")

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Input MRI slice", use_column_width=True)

if st.button("Get Answer"):
    if uploaded is None:
        st.warning("Please upload an image first.")
    else:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            img.save(tmp.name)
            out = st.session_state["_pred"].predict(tmp.name, question)

        st.subheader(f"Answer: {out['answer']}")
        st.write(f"Confidence: {out['confidence']:.3f}")
        st.caption("Top candidates before reranking:")
        st.json({c: f"{p:.3f}" for c, p in out["candidates"]})
