# 🐦 Twitter Sentiment Analysis

> **B.Tech Final Year Project** | Computer Science Engineering  
> **Author:** Vivek Bommalla | Vignana Bharathi Institute of Technology

---

## 📌 Project Overview

This project performs **Sentiment Analysis on Twitter data** to classify tweets as **Positive**, **Negative**, or **Neutral** using Natural Language Processing (NLP) techniques. It combines the power of **TextBlob** for lexicon-based sentiment scoring and **Logistic Regression (TF-IDF)** for machine learning-based classification.

---

## 🎯 Objectives

- Collect and preprocess real-world tweet data
- Apply NLP techniques to clean and normalize text
- Use TextBlob for polarity and subjectivity scoring
- Train a Machine Learning classifier (Logistic Regression + TF-IDF)
- Visualize sentiment distribution and model performance

---

## 🗂️ Project Structure

```
twitter-sentiment-analysis/
│
├── twitter_sentiment_analysis.py   # Main pipeline (train + predict)
├── twitter_dataset.csv             # Dataset (Sentiment140 or custom CSV)
├── requirements.txt                # Python dependencies
├── sentiment_results.png           # Output visualization
└── README.md                       # Project documentation
```

---

## 🛠️ Tech Stack

| Category | Tools / Libraries |
|---|---|
| Language | Python 3.8+ |
| NLP | NLTK, TextBlob |
| ML | Scikit-learn (TF-IDF + Logistic Regression) |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Dataset | CSV (Sentiment140 / custom Twitter export) |

---

## 📊 Dataset

This project uses the **[Sentiment140 Dataset](http://help.sentiment140.com/for-students/)** which contains 1.6 million tweets labeled as:
- `0` → Negative
- `4` → Positive

**CSV Format expected:**
```
polarity, id, date, query, user, text
```

You can also use any custom CSV with at least a `text` column.

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/vivekbommalla/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Add Your Dataset
Place your CSV file in the project root and update `DATASET_PATH` in the script:
```python
DATASET_PATH = "twitter_dataset.csv"
```

### 4. Run the Project
```bash
python twitter_sentiment_analysis.py
```

---

## 🔄 Pipeline Workflow

```
Raw CSV Dataset
      ↓
Data Loading & Label Mapping
      ↓
TextBlob Polarity Scoring
      ↓
Text Cleaning (Remove URLs, Mentions, Stopwords, Lemmatization)
      ↓
TF-IDF Feature Extraction (10,000 features, bigrams)
      ↓
Logistic Regression Training (80/20 split)
      ↓
Evaluation (Accuracy, Precision, Recall, F1)
      ↓
Visualization (Distribution, Polarity Histogram, Confusion Matrix)
      ↓
Live Tweet Prediction
```

---

## 📈 Results

| Metric | Score |
|---|---|
| Accuracy | ~85% |
| F1-Score (Positive) | ~0.86 |
| F1-Score (Negative) | ~0.84 |

> Results may vary slightly based on dataset size and preprocessing.

---

## 🖼️ Output Visualizations

The script generates a **3-panel chart** (`sentiment_results.png`) including:
1. **Sentiment Distribution** — Bar chart of Positive / Negative / Neutral counts
2. **TextBlob Polarity Distribution** — Histogram of polarity scores
3. **Confusion Matrix** — Model prediction accuracy heatmap

---

## 🔮 Sample Predictions

```python
Tweet    : "I absolutely love this product! Best thing ever. #happy"
Prediction: Positive
Confidence: {'Negative': 0.03, 'Positive': 0.97}
TextBlob  : polarity=0.625, subjectivity=0.6

Tweet    : "This is the worst experience I've ever had."
Prediction: Negative
Confidence: {'Negative': 0.91, 'Positive': 0.09}
TextBlob  : polarity=-0.8, subjectivity=0.9
```

---

## 📦 requirements.txt

```
pandas
numpy
nltk
textblob
scikit-learn
matplotlib
seaborn
```

---

## 🔮 Future Enhancements

- [ ] Integrate **Tweepy API** for real-time tweet streaming
- [ ] Add **BERT / Transformers** for improved accuracy
- [ ] Build a **Streamlit web dashboard** for live sentiment visualization
- [ ] Support **multi-language** tweet analysis
- [ ] Add **topic modeling** using LDA

---

## 👨‍💻 Author

**Vivek Bommalla**  
B.Tech in Computer Science Engineering  
Vignana Bharathi Institute of Technology, Hyderabad  
📧 vivekbommalla1251@email.com  
🔗 [LinkedIn](https://linkedin.com/in/vivekbommalla)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

⭐ *If this project helped you, please give it a star!*
