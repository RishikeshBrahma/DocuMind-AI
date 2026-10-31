"""Evaluation dashboard page."""
import streamlit as st
from app.ui.auth import require_sign_in
import json
from pathlib import Path

st.set_page_config(page_title="Evaluation | DocuMind-AI", page_icon="📈", layout="wide")
if not require_sign_in():
    st.stop()
st.title("📈 Evaluation Dashboard")

st.markdown("Assess extraction accuracy and retrieval quality.")

# Load ground truth
gt_path = Path("evaluation/ground_truth.json")
if gt_path.exists():
    with open(gt_path) as f:
        gt = json.load(f)
    st.info(f"Ground truth version: {gt.get('version', 'unknown')}")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Ground Truth Documents", len(gt.get("documents", [])))
    with col2:
        st.metric("QA Evaluation Pairs", len(gt.get("qa_pairs", [])))
else:
    st.warning("No ground truth file found. Add data to `evaluation/ground_truth.json`.")

st.markdown("---")

st.subheader("Extraction Accuracy")
st.markdown("""
Upload ground truth extraction data and compare against system outputs 
to measure field-level accuracy.
""")

st.subheader("Retrieval Quality")
st.markdown("""
Evaluate RAG retrieval with metrics:
- **Precision@K**: How many retrieved passages are relevant
- **Recall@K**: How many relevant passages were retrieved  
- **MRR**: Mean Reciprocal Rank of first relevant result
""")

if st.button("Run Evaluation"):
    st.info("Add ground truth data to `evaluation/ground_truth.json` to run evaluations.")
