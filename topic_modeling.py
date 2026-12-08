
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD

# Load processed reviews
df = pd.read_csv("data/processed_reviews.csv")

documents = df["cleaned_review"].fillna("").tolist()

# -------------------------------
# 1. LDA TOPIC MODELLING
# -------------------------------

print("\n========== LDA TOPIC MODELLING ==========")

count_vectorizer = CountVectorizer(
    max_features=1000,
    stop_words="english"
)

count_matrix = count_vectorizer.fit_transform(documents)

lda = LatentDirichletAllocation(
    n_components=3,
    random_state=42
)

lda.fit(count_matrix)

words = count_vectorizer.get_feature_names_out()

for index, topic in enumerate(lda.components_):
    top_words = [words[i] for i in topic.argsort()[-8:][::-1]]
    print(f"\nLDA Topic {index+1}: {', '.join(top_words)}")


# -------------------------------
# 2. LSA TOPIC MODELLING
# -------------------------------

print("\n========== LSA TOPIC MODELLING ==========")

tfidf = TfidfVectorizer(
    max_features=1000,
    stop_words="english"
)

tfidf_matrix = tfidf.fit_transform(documents)

lsa = TruncatedSVD(
    n_components=3,
    random_state=42
)

lsa.fit(tfidf_matrix)

terms = tfidf.get_feature_names_out()

for index, topic in enumerate(lsa.components_):
    top_words = [terms[i] for i in topic.argsort()[-8:][::-1]]
    print(f"\nLSA Topic {index+1}: {', '.join(top_words)}")


print("\nTopic modelling completed!")
