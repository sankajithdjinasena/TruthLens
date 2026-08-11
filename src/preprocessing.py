import pandas as pd
import numpy as np
import re
from pathlib import Path
from sklearn.model_selection import train_test_split
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

REUTERS_DATELINE = re.compile(r"^\s*([A-Z0-9][A-Za-z0-9,./\s]{0,80})?\(Reuters\)\s*-\s*")


def strip_dateline(text: str) -> str:
    return REUTERS_DATELINE.sub("", text)


SOURCE_LEAK_WORDS = {"reuters", "getty"}
SOURCE_LEAK_PHRASES = ["featured image", "image via"]


def strip_leak_phrases(text: str) -> str:
    for phrase in SOURCE_LEAK_PHRASES:
        text = text.replace(phrase, " ")
    return text


def clean_text(text: str) -> str:
    text = strip_dateline(text)
    text = text.lower()
    text = strip_leak_phrases(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"[^a-z\s]", " ", text)                   # punctuation & digits
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split()
              if t not in STOPWORDS and t not in SOURCE_LEAK_WORDS and len(t) > 2]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def main():
    print("Loading raw data...")
    true_df = pd.read_csv(RAW / "True.csv")
    fake_df = pd.read_csv(RAW / "Fake.csv")

    true_df["label"] = 0
    fake_df["label"] = 1
    df = pd.concat([true_df, fake_df], ignore_index=True)
    print(f"Loaded {len(df)} total articles")

    # Drop leaky / unused columns (confirmed in EDA: subject perfectly predicts label)
    df = df.drop(columns=["subject", "date"])

    # Combine title + text as the raw content field
    df["content_raw"] = df["title"].astype(str) + ". " + df["text"].astype(str)

    print("Cleaning text (this takes a minute)...")
    df["content_clean"] = df["content_raw"].apply(clean_text)

    # Drop duplicates and near-empty rows after cleaning
    before = len(df)
    df = df.drop_duplicates(subset=["content_clean"])
    df = df[df["content_clean"].str.split().apply(len) >= 10]
    print(f"Dropped {before - len(df)} duplicate/near-empty rows")

    df["word_count"] = df["content_clean"].str.split().apply(len)
    print(f"Final dataset size: {len(df)}")
    print(df["label"].value_counts(normalize=True).rename({0: "real", 1: "fake"}))

    # Stratified split: 70% train, 15% val, 15% test
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42
    )

    keep_cols = ["content_clean", "label"]
    train_df[keep_cols].to_csv(PROCESSED / "train.csv", index=False)
    val_df[keep_cols].to_csv(PROCESSED / "val.csv", index=False)
    test_df[keep_cols].to_csv(PROCESSED / "test.csv", index=False)

    print(f"\nSaved:")
    print(f"  train.csv -> {len(train_df)} rows")
    print(f"  val.csv   -> {len(val_df)} rows")
    print(f"  test.csv  -> {len(test_df)} rows")
    print(f"\nAll saved to {PROCESSED}")


if __name__ == "__main__":
    main()