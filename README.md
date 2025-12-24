# ⌚ Wearables Intelligence: Sentiment & Prediction

A Python-based refactor and enhancement of the original "Wearable Technology" report. This suite transitions from basic statistical inference to high-fidelity predictive modeling.

## 🚀 Key Improvements (Over RPubs Version)
- **Predictive Layer**: Implemented a **K-Nearest Neighbors (KNN)** classifier to identify brand categories based on sentiment profiles and engagement metrics.
- **Modern Sentiment Engine**: Utilizes **VADER (Valence Aware Dictionary and sEntiment Reasoner)**, specifically tuned for social media (Twitter) nuances like emojis and slang.
- **Statistical Rigor**: Retained the **ANOVA and Tukey HSD** pipeline for multi-brand comparison while adding machine learning validation scores (F1, Precision, Recall).

## 🛠 Features
- **Data Cleaning**: Automated scrubbing of HTML tags, URLs, and non-ASCII character noise.
- **Lexicon Comparison**: Brand-level sentiment profiling for Apple, Samsung, and Fitbit.
- **Model Evaluation**: Confusion matrices and classification reports for the KNN engine.

## 💻 Setup
1. **Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Run Analysis**:
   ```bash
   python3 analysis.py
   ```

---
© 2025 Ted Dickey Analytics
