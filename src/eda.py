
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from pathlib import Path
import re

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
FIG = Path(__file__).resolve().parent.parent / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")
summary_lines = []

def log(msg):
    print(msg)
    summary_lines.append(msg)

# ---------- Load ----------
true_df = pd.read_csv(RAW / "True.csv")
fake_df = pd.read_csv(RAW / "Fake.csv")

true_df["label"] = 0  # real
fake_df["label"] = 1  # fake

df = pd.concat([true_df, fake_df], ignore_index=True)
log(f"Total articles: {len(df)}")
log(f"Real: {len(true_df)} | Fake: {len(fake_df)}")
log(f"Missing values:\n{df.isnull().sum()}")

# ---------- 1. Class balance ----------
plt.figure(figsize=(5, 4))
sns.countplot(x="label", data=df, palette=["#2E86AB", "#E63946"])
plt.xticks([0, 1], ["Real", "Fake"])
plt.title("Class Distribution: Real vs Fake News")
plt.ylabel("Number of Articles")
plt.tight_layout()
plt.savefig(FIG / "class_balance.png", dpi=150)
plt.close()
log("Saved class_balance.png")

# ---------- 2. Subject leakage check ----------
log("\nSubject distribution by label (leakage check):")
subj_table = pd.crosstab(df["subject"], df["label"])
log(str(subj_table))

plt.figure(figsize=(8, 5))
subj_table.plot(kind="bar", stacked=True, color=["#2E86AB", "#E63946"])
plt.title("Subject Tag Distribution by Label (0=Real, 1=Fake)")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(FIG / "subject_leakage.png", dpi=150)
plt.close()
log("Saved subject_leakage.png -- confirms subject column leaks the label; excluded from features")

# ---------- 3. Article length distribution ----------
df["text_len"] = df["text"].str.len()
df["word_count"] = df["text"].str.split().apply(len)

plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="word_count", hue="label", bins=60, kde=True,
             palette=["#2E86AB", "#E63946"], element="step")
plt.title("Article Word Count Distribution (Real vs Fake)")
plt.xlim(0, 1500)
plt.tight_layout()
plt.savefig(FIG / "word_count_distribution.png", dpi=150)
plt.close()
log("Saved word_count_distribution.png")

log(f"\nAvg word count - Real: {df[df.label==0].word_count.mean():.1f}")
log(f"Avg word count - Fake: {df[df.label==1].word_count.mean():.1f}")

# ---------- 4. Word clouds ----------
def clean_for_wc(text_series, sample_n=3000):
    sample = text_series.sample(min(sample_n, len(text_series)), random_state=42)
    text = " ".join(sample.astype(str))
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return text.lower()

for label_val, label_name in [(0, "real"), (1, "fake")]:
    subset_text = clean_for_wc(df[df.label == label_val]["text"])
    wc = WordCloud(width=900, height=500, background_color="white",
                    colormap="viridis", max_words=100).generate(subset_text)
    plt.figure(figsize=(9, 5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"Most Frequent Words - {label_name.capitalize()} News")
    plt.tight_layout()
    plt.savefig(FIG / f"wordcloud_{label_name}.png", dpi=150)
    plt.close()
    log(f"Saved wordcloud_{label_name}.png")

# ---------- Save summary ----------
out_path = FIG.parent / "eda_summary.txt"
out_path.write_text("\n".join(summary_lines))
log(f"\nEDA complete. Summary written to {out_path}")