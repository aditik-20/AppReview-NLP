
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from collections import Counter

# Load processed reviews
df = pd.read_csv("data/processed_reviews.csv")

# Remove empty reviews for N-gram analysis
documents = df["cleaned_review"].dropna()
documents = documents[documents.str.strip() != ""]

print("Total reviews used:", len(documents))

# Combine all cleaned reviews
text = " ".join(documents)

# Function to generate N-grams
def generate_ngrams(text, n):

    vectorizer = CountVectorizer(
        ngram_range=(n, n),
        max_features=15,
        token_pattern=r"(?u)\b\w+\b"
    )

    matrix = vectorizer.fit_transform([text])

    words = vectorizer.get_feature_names_out()
    frequencies = matrix.toarray()[0]

    result = sorted(
        zip(words, frequencies),
        key=lambda x: x[1],
        reverse=True
    )

    return result


# UNIGRAM
print("\n========== UNIGRAM ==========")

for word, count in generate_ngrams(text, 1):
    print(word, ":", count)


# BIGRAM
print("\n========== BIGRAM ==========")

for word, count in generate_ngrams(text, 2):
    print(word, ":", count)


# TRIGRAM
print("\n========== TRIGRAM ==========")

for word, count in generate_ngrams(text, 3):
    print(word, ":", count)


print("\nN-gram analysis completed!")
