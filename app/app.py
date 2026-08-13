"""
TruthLens - Interactive Demo
Run: streamlit run app/app.py
(Run this from the project root, after train_ml.py and train_dl.py have completed.)
"""

import streamlit as st
import joblib
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
sys.path.append(str(ROOT / "src"))

from preprocessing import clean_text  # reuse the exact same cleaning used in training

st.set_page_config(page_title="TruthLens", page_icon="🔍", layout="centered")

st.title("🔍 TruthLens")
st.caption("Fake News Detection using NLP, Machine Learning & Deep Learning")
st.write(
    "Paste a news headline and/or article text below. TruthLens will classify it "
    "as **Real** or **Fake** based on patterns learned from thousands of labeled "
    "news articles. This is a decision-support tool, not a fact-checker — it does "
    "not verify claims against real-world sources."
)

@st.cache_resource
def load_ml_models():
    vectorizer = joblib.load(MODELS / "tfidf_vectorizer.pkl")
    model = joblib.load(MODELS / "linear_svm.pkl")  # best-performing classical model
    return vectorizer, model

vectorizer, ml_model = load_ml_models()

use_lstm = False
lstm_model = None
tokenizer = None
if (MODELS / "lstm_model.keras").exists():
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    lstm_model = load_model(MODELS / "lstm_model.keras")
    with open(MODELS / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    use_lstm = True

text_input = st.text_area("News headline / article text", height=200,
                           placeholder="Paste a headline or full article text here...")

model_choice = st.radio(
    "Model to use",
    ["Linear SVM (classical ML)"] + (["LSTM (Deep Learning)"] if use_lstm else []),
    horizontal=True,
)

if st.button("Classify", type="primary"):
    if not text_input.strip():
        st.warning("Please paste some text first.")
    else:
        cleaned = clean_text(text_input)

        if model_choice.startswith("Linear SVM"):
            vec = vectorizer.transform([cleaned])
            pred = ml_model.predict(vec)[0]
            # LinearSVC has no predict_proba by default; use decision_function as a confidence proxy
            score = ml_model.decision_function(vec)[0]
            confidence = min(abs(score) / 3, 1.0)  # rough normalization for display
        else:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            seq = pad_sequences(tokenizer.texts_to_sequences([cleaned]), maxlen=300, padding="post", truncating="post")
            prob = lstm_model.predict(seq).flatten()[0]
            pred = int(prob >= 0.5)
            confidence = prob if pred == 1 else (1 - prob)

        label = "🚩 Likely FAKE" if pred == 1 else "✅ Likely REAL"
        color = "red" if pred == 1 else "green"
        st.markdown(f"### :{color}[{label}]")
        st.progress(float(confidence))
        st.caption(f"Confidence: {confidence*100:.1f}%")

        with st.expander("See cleaned text used for prediction"):
            st.write(cleaned if cleaned else "(empty after cleaning)")

st.divider()
st.caption(
    "TruthLens — Capstone Project in Data Science II (DS3206), "
    "Department of Data Science, Sabaragamuwa University of Sri Lanka."
)
