"""
TruthLens - Classical ML Baselines
Chapter 4 support: Modeling and Analysis

Trains 4 classical models on TF-IDF features: Logistic Regression, Linear SVM,
Random Forest, Naive Bayes. Saves trained models + vectorizer + a comparison
table (metrics on the validation set).

Run: python src/train_ml.py
"""

import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS = Path(__file__).resolve().parent.parent / "models"
REPORTS = Path(__file__).resolve().parent.parent / "reports"
MODELS.mkdir(parents=True, exist_ok=True)

print("Loading processed data...")
train_df = pd.read_csv(PROCESSED / "train.csv").dropna(subset=["content_clean"])
val_df = pd.read_csv(PROCESSED / "val.csv").dropna(subset=["content_clean"])

X_train_text, y_train = train_df["content_clean"], train_df["label"]
X_val_text, y_val = val_df["content_clean"], val_df["label"]

print("Fitting TF-IDF vectorizer...")
vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3)
X_train = vectorizer.fit_transform(X_train_text)
X_val = vectorizer.transform(X_val_text)
joblib.dump(vectorizer, MODELS / "tfidf_vectorizer.pkl")
print(f"TF-IDF vocab size: {len(vectorizer.vocabulary_)}")

models = {
    "logistic_regression": LogisticRegression(max_iter=1000, C=1.0),
    "linear_svm": LinearSVC(max_iter=2000),
    "random_forest": RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1, random_state=42),
    "naive_bayes": MultinomialNB(),
}

results = []
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y_val, preds, average="binary")
    print(f"  Accuracy: {acc:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    results.append({"model": name, "accuracy": acc, "precision": precision, "recall": recall, "f1": f1})
    joblib.dump(model, MODELS / f"{name}.pkl")

results_df = pd.DataFrame(results).sort_values("f1", ascending=False)
print("\n=== Classical ML Comparison (validation set) ===")
print(results_df.to_string(index=False))

results_df.to_csv(REPORTS / "ml_comparison.csv", index=False)
print(f"\nSaved comparison table to {REPORTS / 'ml_comparison.csv'}")
print(f"Saved trained models + vectorizer to {MODELS}")
