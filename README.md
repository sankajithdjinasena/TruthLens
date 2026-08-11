# TruthLens — Fake News Detection using NLP, Machine Learning & Deep Learning

**Capstone Project in Data Science II (DS3206)**
Department of Data Science, Faculty of Computing, Sabaragamuwa University of Sri Lanka

---

## 1. Problem Statement

The rapid spread of misinformation through digital news platforms and social media
has made it increasingly difficult for readers to distinguish credible journalism
from fabricated or misleading content. Manual fact-checking cannot scale to the
volume of content published daily, creating a need for automated systems that can
flag potentially fake news articles with high accuracy and transparency.

**TruthLens** addresses this problem by building and comparing multiple text
classification approaches — from classical Machine Learning to Deep Learning — to
automatically classify a news article as **Real** or **Fake** based on its content.

## 2. Motivation

- Misinformation has measurable real-world consequences: influencing elections,
  public health decisions, and social trust in institutions.
- A working, interpretable classifier demonstrates the complete data science
  lifecycle: problem formulation → data acquisition → preprocessing → modeling →
  evaluation → deployment (demo).
- Comparing classical ML against Deep Learning approaches on the same problem
  provides a meaningful basis for methodological discussion in the final report.

## 3. Objectives

1. Acquire and explore a real-world labeled news dataset (real vs. fake).
2. Perform thorough text preprocessing and exploratory data analysis (EDA).
3. Engineer features using NLP techniques (TF-IDF, word embeddings).
4. Train and evaluate classical ML models (Logistic Regression, SVM, Random Forest,
   Naive Bayes) as baselines.
5. Train and evaluate a Deep Learning model (LSTM / fine-tuned transformer) and
   compare performance against the ML baselines.
6. Build a simple interactive demo where a user can paste a headline/article and
   receive a Real/Fake prediction with a confidence score.
7. Document findings, limitations, and ethical considerations in the final report.

## 4. Dataset

**Source:** ISOT Fake News Dataset (University of Victoria) — collected from
real-world sources. Real articles were crawled from Reuters.com; fake articles
were collected from unreliable sources flagged by PolitiFact and Wikipedia.

| File | Description | Rows |
|------|-------------|------|
| `data/raw/True.csv` | Real news articles (Reuters) | 21,417 |
| `data/raw/Fake.csv` | Fake news articles | 23,481 |

**Columns:** `title`, `text`, `subject`, `date`

**Known data quality issue (documented for transparency):** the `subject`
column is a near-perfect label leak — all `True.csv` rows are tagged
`politicsNews`/`worldnews` while `Fake.csv` spans several different tags. The
`subject` and `date` columns are therefore **excluded** from model features to
avoid trivial/artificial accuracy; only `title` and `text` are used.

## 5. Methodology (planned pipeline)

1. **Data Acquisition** — done (see above).
2. **Data Cleaning & Preprocessing** — lowercasing, punctuation/stopword removal,
   lemmatization, handling of source-artifact phrases (e.g., leading
   `"WASHINGTON (Reuters) -"` tags), train/validation/test split.
3. **Exploratory Data Analysis** — class balance, article length distribution,
   word frequency / word clouds per class, subject distribution (and leakage
   discussion).
4. **Feature Engineering** — TF-IDF vectors for classical ML; tokenized sequences
   / embeddings for the Deep Learning model.
5. **Modeling**
   - Classical ML baselines: Logistic Regression, Linear SVM, Random Forest, Naive Bayes
   - Deep Learning: LSTM (and/or fine-tuned DistilBERT if time and compute allow)
6. **Evaluation** — accuracy, precision, recall, F1-score, confusion matrix, ROC-AUC;
   comparison table across all models.
7. **Interpretation** — most informative words/features, error analysis on
   misclassified samples.
8. **Demo** — lightweight Streamlit app for live prediction.

## 6. Project Structure

```
truthlens/
├── data/
│   ├── raw/            # original True.csv, Fake.csv
│   └── processed/      # cleaned/split datasets
├── notebooks/          # exploratory notebooks (EDA, prototyping)
├── src/                # reusable python modules (preprocessing, training, evaluation)
├── models/             # saved trained models
├── reports/
│   └── figures/        # plots and visualizations for the report
├── app/                # Streamlit demo app
├── requirements.txt
└── README.md
```

## 7. Tools & Technologies

- **Language:** Python 3
- **Data handling:** pandas, numpy
- **NLP:** nltk / spaCy, scikit-learn (TfidfVectorizer)
- **ML:** scikit-learn (Logistic Regression, SVM, Random Forest, Naive Bayes)
- **Deep Learning:** TensorFlow/Keras or PyTorch (LSTM), optionally HuggingFace
  Transformers (DistilBERT)
- **Visualization:** matplotlib, seaborn, wordcloud
- **Demo:** Streamlit
- **Version control:** Git / GitHub

## 8. Expected Outcomes

- A comparative benchmark of classical ML vs. Deep Learning for fake news
  detection on the ISOT dataset.
- An interpretable, working classifier with a live demo interface.
- A final report and presentation documenting the full data science lifecycle,
  in line with DS3206 departmental guidelines.

## 9. Limitations (to expand in final report)

- Dataset is US-politics/news-heavy (2016–2017 era); generalization to other
  domains, languages, or more recent misinformation styles is limited.
- `subject`/`date` leakage risk noted and mitigated by exclusion from features.
- Classifies based on writing style/content patterns, not real-time fact
  verification against external sources.

## 10. Author

**Sankajith** — Data Science Undergraduate, Sabaragamuwa University of Sri Lanka
Capstone Project in Data Science II (DS3206), 2025/2026
"# TruthLens" 
