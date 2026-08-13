"""
TruthLens - Final Evaluation
Chapter 5 support: Results, Insights, and Discussion

Loads all trained models (4 classical ML + LSTM) and evaluates them on the
held-out TEST set (never touched until now), producing a final comparison
table and confusion matrices for the report.

Run: python src/evaluate.py
(Run this only after train_ml.py and train_dl.py have both completed.)
"""

import pandas as pd
import numpy as np
import joblib
import pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix
)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS = Path(__file__).resolve().parent.parent / "models"
REPORTS = Path(__file__).resolve().parent.parent / "reports"
FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

MAX_LEN = 300

print("Loading test set...")
test_df = pd.read_csv(PROCESSED / "test.csv").dropna(subset=["content_clean"])
X_test_text, y_test = test_df["content_clean"], test_df["label"]

results = []
all_preds = {}

# ---------- Classical ML models ----------
print("Loading TF-IDF vectorizer + classical ML models...")
vectorizer = joblib.load(MODELS / "tfidf_vectorizer.pkl")
X_test_tfidf = vectorizer.transform(X_test_text)

ml_model_files = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "random_forest": "Random Forest",
    "naive_bayes": "Naive Bayes",
}

for fname, display_name in ml_model_files.items():
    path = MODELS / f"{fname}.pkl"
    if not path.exists():
        print(f"  Skipping {display_name} (not found, run train_ml.py first)")
        continue
    model = joblib.load(path)
    preds = model.predict(X_test_tfidf)
    all_preds[display_name] = preds
    acc = accuracy_score(y_test, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary")
    results.append({"model": display_name, "accuracy": acc, "precision": precision, "recall": recall, "f1": f1})
    print(f"  {display_name}: acc={acc:.4f} f1={f1:.4f}")

# ---------- Deep Learning model (LSTM) ----------
lstm_path = MODELS / "lstm_model.keras"
if lstm_path.exists():
    print("Loading LSTM model + tokenizer...")
    lstm_model = load_model(lstm_path)
    with open(MODELS / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test_text), maxlen=MAX_LEN, padding="post", truncating="post")
    preds_prob = lstm_model.predict(X_test_seq).flatten()
    preds = (preds_prob >= 0.5).astype(int)
    all_preds["LSTM"] = preds
    acc = accuracy_score(y_test, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary")
    results.append({"model": "LSTM", "accuracy": acc, "precision": precision, "recall": recall, "f1": f1})
    print(f"  LSTM: acc={acc:.4f} f1={f1:.4f}")
else:
    print("  Skipping LSTM (not found, run train_dl.py first)")

# ---------- Final comparison table ----------
results_df = pd.DataFrame(results).sort_values("f1", ascending=False)
print("\n=== FINAL MODEL COMPARISON (test set) ===")
print(results_df.to_string(index=False))
results_df.to_csv(REPORTS / "final_comparison.csv", index=False)

# ---------- Comparison bar chart ----------
plt.figure(figsize=(8, 5))
melted = results_df.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1"],
                          var_name="metric", value_name="score")
sns.barplot(data=melted, x="model", y="score", hue="metric")
plt.title("Model Comparison on Test Set")
plt.ylim(0, 1.05)
plt.xticks(rotation=20, ha="right")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(FIG / "model_comparison.png", dpi=150)
plt.close()
print(f"\nSaved model_comparison.png")

# ---------- Confusion matrices ----------
n_models = len(all_preds)
fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))
if n_models == 1:
    axes = [axes]
for ax, (name, preds) in zip(axes, all_preds.items()):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"], ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(FIG / "confusion_matrices.png", dpi=150)
plt.close()
print(f"Saved confusion_matrices.png")

print(f"\nAll results saved to {REPORTS}")
print(f"Best model: {results_df.iloc[0]['model']} (F1={results_df.iloc[0]['f1']:.4f})")
