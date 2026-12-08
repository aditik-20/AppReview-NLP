
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import resample

df = pd.read_csv("data/processed_reviews.csv")

# Remove neutral reviews
df = df[df["sentiment"] != "Neutral"].copy()
df["cleaned_review"] = df["cleaned_review"].fillna("")

# Split dataset
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["sentiment"]
)

# Balance training data
majority = train_df[train_df["sentiment"] == "Positive"]
minority = train_df[train_df["sentiment"] == "Negative"]

minority_up = resample(
    minority, replace=True,
    n_samples=len(majority), random_state=42
)

balanced_train = pd.concat([majority, minority_up])

X_train_text = balanced_train["cleaned_review"]
y_train = balanced_train["sentiment"]

X_test_text = test_df["cleaned_review"]
y_test = test_df["sentiment"]

# TF-IDF
vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# SAVE MODEL AND VECTORIZER
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")

# Evaluation
y_pred = model.predict(X_test)

print("\nTF-IDF + NAIVE BAYES RESULTS")
print("--------------------------------")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Custom prediction
sample = ["The application is amazing and music quality is excellent"]
sample_vector = vectorizer.transform(sample)

print("\nCustom Review:", sample[0])
print("Predicted Sentiment:", model.predict(sample_vector)[0])
