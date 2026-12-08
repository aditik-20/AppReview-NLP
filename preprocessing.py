
import pandas as pd
import re
import os
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def clean_text(text):

    # 1. Lowercase
    text = str(text).lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # 3. Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # 4. Tokenization
    words = text.split()

    # 5. Stopword removal
    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


if __name__ == "__main__":

    print("Loading Spotify reviews...")

    df = pd.read_csv("data/reviews.csv")

    print("Total reviews:", len(df))

    print("Applying preprocessing...")

    df["cleaned_review"] = df["review"].apply(clean_text)

    df["sentiment"] = df["rating"].apply(
        lambda x: "Positive" if x >= 4
        else ("Negative" if x <= 2 else "Neutral")
    )

    os.makedirs("data", exist_ok=True)

    df.to_csv("data/processed_reviews.csv", index=False)

    print("\nPreprocessing completed!")

    print(df[["review", "cleaned_review", "rating", "sentiment"]].head())

    print("\nSentiment Distribution:")
    print(df["sentiment"].value_counts())

    print("\nSaved: data/processed_reviews.csv")
