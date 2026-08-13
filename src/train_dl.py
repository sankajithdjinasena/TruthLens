"""
TruthLens - Deep Learning Model (LSTM)
Chapter 4 support: Modeling and Analysis

Trains an LSTM-based sequence classifier for comparison against the classical
ML baselines. Saves the trained model, tokenizer, and validation metrics.

Run: python src/train_dl.py
"""

import pandas as pd
import numpy as np
import json
import pickle
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS = Path(__file__).resolve().parent.parent / "models"
REPORTS = Path(__file__).resolve().parent.parent / "reports"
MODELS.mkdir(parents=True, exist_ok=True)

MAX_VOCAB = 20000
MAX_LEN = 300
EMBED_DIM = 100

print("Loading processed data...")
train_df = pd.read_csv(PROCESSED / "train.csv").dropna(subset=["content_clean"])
val_df = pd.read_csv(PROCESSED / "val.csv").dropna(subset=["content_clean"])

X_train_text, y_train = train_df["content_clean"], train_df["label"].values
X_val_text, y_val = val_df["content_clean"], val_df["label"].values

print("Tokenizing...")
tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train_text)

X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train_text), maxlen=MAX_LEN, padding="post", truncating="post")
X_val_seq = pad_sequences(tokenizer.texts_to_sequences(X_val_text), maxlen=MAX_LEN, padding="post", truncating="post")

with open(MODELS / "tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("Building LSTM model...")
model = Sequential([
    Embedding(input_dim=MAX_VOCAB, output_dim=EMBED_DIM),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dropout(0.4),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

print("\nTraining LSTM (this may take a while on CPU)...")
history = model.fit(
    X_train_seq, y_train,
    validation_data=(X_val_seq, y_val),
    epochs=8,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1,
)

model.save(MODELS / "lstm_model.keras")

preds_prob = model.predict(X_val_seq).flatten()
preds = (preds_prob >= 0.5).astype(int)
acc = accuracy_score(y_val, preds)
precision, recall, f1, _ = precision_recall_fscore_support(y_val, preds, average="binary")

print(f"\n=== LSTM Results (validation set) ===")
print(f"Accuracy: {acc:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

result = {"model": "lstm", "accuracy": acc, "precision": precision, "recall": recall, "f1": f1}
with open(REPORTS / "dl_result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"Saved model to {MODELS / 'lstm_model.keras'}")
print(f"Saved result to {REPORTS / 'dl_result.json'}")
