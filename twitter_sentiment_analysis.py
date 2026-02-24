# ============================================================
# Twitter Sentiment Analysis
# B.Tech Final Year Project
# Author: Vivek Bommalla
# Tech Stack: Python, NLTK, TextBlob, Tweepy, CSV Dataset
# ============================================================

import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# ============================================================
# 1. DATA LOADING
# ============================================================

def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load Twitter dataset from a CSV file.
    Expected columns: 'text', 'sentiment' (or auto-labeled via TextBlob).
    """
    print(f"[INFO] Loading dataset from: {filepath}")
    df = pd.read_csv(filepath, encoding='latin-1')

    # Handle common dataset formats (e.g., Sentiment140)
    if 'text' not in df.columns:
        # Sentiment140 format: polarity, id, date, query, user, text
        df.columns = ['polarity', 'id', 'date', 'query', 'user', 'text']
        df['sentiment'] = df['polarity'].map({0: 'Negative', 4: 'Positive'})

    print(f"[INFO] Dataset loaded: {len(df)} records")
    print(df['sentiment'].value_counts())
    return df


# ============================================================
# 2. TEXT PREPROCESSING
# ============================================================

class TweetPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def clean(self, text: str) -> str:
        """Full preprocessing pipeline for a single tweet."""
        # Lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        # Remove @mentions
        text = re.sub(r'@\w+', '', text)
        # Remove hashtag symbol (keep word)
        text = re.sub(r'#', '', text)
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Tokenize
        tokens = word_tokenize(text)
        # Remove stopwords and lemmatize
        tokens = [
            self.lemmatizer.lemmatize(t)
            for t in tokens
            if t not in self.stop_words and len(t) > 2
        ]
        return ' '.join(tokens)

    def preprocess_df(self, df: pd.DataFrame) -> pd.DataFrame:
        print("[INFO] Preprocessing tweets...")
        df = df.copy()
        df['cleaned_text'] = df['text'].apply(self.clean)
        df.dropna(subset=['cleaned_text'], inplace=True)
        df = df[df['cleaned_text'].str.strip() != '']
        print(f"[INFO] Preprocessing complete. {len(df)} usable records.")
        return df


# ============================================================
# 3. SENTIMENT LABELING (TextBlob — for unlabeled datasets)
# ============================================================

def label_with_textblob(df: pd.DataFrame) -> pd.DataFrame:
    """
    Auto-label tweets using TextBlob polarity if no 'sentiment' column exists.
    Polarity: [-1, -0.1) → Negative | [-0.1, 0.1] → Neutral | (0.1, 1] → Positive
    """
    print("[INFO] Labeling sentiments using TextBlob...")

    def get_sentiment(text):
        polarity = TextBlob(text).sentiment.polarity
        if polarity > 0.1:
            return 'Positive'
        elif polarity < -0.1:
            return 'Negative'
        else:
            return 'Neutral'

    df['textblob_polarity'] = df['text'].apply(lambda t: TextBlob(t).sentiment.polarity)
    df['textblob_subjectivity'] = df['text'].apply(lambda t: TextBlob(t).sentiment.subjectivity)

    if 'sentiment' not in df.columns:
        df['sentiment'] = df['text'].apply(get_sentiment)

    return df


# ============================================================
# 4. FEATURE EXTRACTION (TF-IDF)
# ============================================================

def extract_features(df: pd.DataFrame):
    """Extract TF-IDF features from cleaned tweets."""
    print("[INFO] Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['sentiment']
    print(f"[INFO] Feature matrix shape: {X.shape}")
    return X, y, vectorizer


# ============================================================
# 5. MODEL TRAINING & EVALUATION
# ============================================================

def train_and_evaluate(X, y):
    """Train Logistic Regression and evaluate performance."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[INFO] Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs',
                               multi_class='auto')
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  Model Accuracy: {acc * 100:.2f}%")
    print(f"{'='*50}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return model, X_test, y_test, y_pred


# ============================================================
# 6. VISUALIZATION
# ============================================================

def plot_results(df: pd.DataFrame, y_test, y_pred):
    """Generate key visualizations."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Twitter Sentiment Analysis — Results", fontsize=16, fontweight='bold')

    # --- Plot 1: Sentiment Distribution ---
    sentiment_counts = df['sentiment'].value_counts()
    colors = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#3498db'}
    sentiment_counts.plot(
        kind='bar', ax=axes[0],
        color=[colors.get(s, '#95a5a6') for s in sentiment_counts.index],
        edgecolor='black'
    )
    axes[0].set_title("Sentiment Distribution")
    axes[0].set_xlabel("Sentiment")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis='x', rotation=0)

    # --- Plot 2: TextBlob Polarity Distribution ---
    if 'textblob_polarity' in df.columns:
        axes[1].hist(df['textblob_polarity'], bins=40,
                     color='steelblue', edgecolor='black', alpha=0.8)
        axes[1].axvline(0, color='red', linestyle='--', label='Neutral Line')
        axes[1].set_title("TextBlob Polarity Distribution")
        axes[1].set_xlabel("Polarity Score")
        axes[1].set_ylabel("Frequency")
        axes[1].legend()

    # --- Plot 3: Confusion Matrix ---
    labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=axes[2])
    axes[2].set_title("Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("sentiment_results.png", dpi=150, bbox_inches='tight')
    print("[INFO] Visualization saved as 'sentiment_results.png'")
    plt.show()


# ============================================================
# 7. LIVE PREDICTION
# ============================================================

def predict_sentiment(text: str, model, vectorizer, preprocessor) -> dict:
    """Predict sentiment for a new tweet."""
    cleaned = preprocessor.clean(text)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    classes = model.classes_

    # Also compute TextBlob score
    blob = TextBlob(text)

    return {
        'original_text': text,
        'cleaned_text': cleaned,
        'model_prediction': prediction,
        'confidence': {cls: round(p, 4) for cls, p in zip(classes, proba)},
        'textblob_polarity': round(blob.sentiment.polarity, 4),
        'textblob_subjectivity': round(blob.sentiment.subjectivity, 4)
    }


# ============================================================
# 8. MAIN PIPELINE
# ============================================================

if __name__ == "__main__":
    # ----------------------------------------------------------
    # CONFIGURATION — update dataset path as needed
    # ----------------------------------------------------------
    DATASET_PATH = "twitter_dataset.csv"   # Replace with your CSV path

    # Step 1: Load
    df = load_dataset(DATASET_PATH)

    # Step 2: TextBlob labeling (polarity scores + auto-label if needed)
    df = label_with_textblob(df)

    # Step 3: Preprocess
    preprocessor = TweetPreprocessor()
    df = preprocessor.preprocess_df(df)

    # Step 4: Feature extraction
    X, y, vectorizer = extract_features(df)

    # Step 5: Train & evaluate
    model, X_test, y_test, y_pred = train_and_evaluate(X, y)

    # Step 6: Visualize
    plot_results(df, y_test, y_pred)

    # Step 7: Live demo predictions
    sample_tweets = [
        "I absolutely love this product! Best thing ever. #happy",
        "This is the worst experience I've ever had. Totally disappointed.",
        "The weather today is okay. Nothing special.",
        "Excited for the upcoming cricket match tonight! #cricket #India"
    ]

    print("\n" + "="*60)
    print("  LIVE PREDICTION DEMO")
    print("="*60)
    for tweet in sample_tweets:
        result = predict_sentiment(tweet, model, vectorizer, preprocessor)
        print(f"\nTweet    : {result['original_text']}")
        print(f"Prediction: {result['model_prediction']}")
        print(f"Confidence: {result['confidence']}")
        print(f"TextBlob  : polarity={result['textblob_polarity']}, "
              f"subjectivity={result['textblob_subjectivity']}")
