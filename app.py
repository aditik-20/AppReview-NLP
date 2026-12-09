
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Spotify Review",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM THEME ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #101510;
    color: #F4F7F4;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #171F19;
    border-right: 1px solid #29352C;
}

[data-testid="stSidebar"] p {
    color: #C1CCC3;
}

h1, h2, h3 {
    color: #F4F7F4 !important;
}

p {
    color: #C1CCC3;
}

.metric-card {
    background: linear-gradient(145deg, #202C23, #19221B);
    border: 1px solid #344538;
    padding: 22px;
    border-radius: 16px;
    min-height: 115px;
}

.metric-label {
    color: #AAB9AD;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #FFFFFF;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-accent {
    color: #1ED760;
}

.section-card {
    background: #1B251E;
    border: 1px solid #304034;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 12px;
}

.review-card {
    background: #1B251E;
    border: 1px solid #304034;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
}

div.stButton > button {
    background: #1ED760;
    color: #101510;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 18px;
}

div.stButton > button:hover {
    background: #43E879;
    color: #101510;
    border: none;
}

.stTextArea textarea, .stTextInput input {
    background: #202A22 !important;
    color: white !important;
    border: 1px solid #405344 !important;
    border-radius: 10px !important;
}

div[data-baseweb="select"] > div {
    background: #202A22;
    border-color: #405344;
}

hr {
    border-color: #304034;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ---------------- PREPROCESSING FUNCTION ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return " ".join(words)


# ---------------- LOAD FILES ----------------
@st.cache_data
def load_data():
    return pd.read_csv("data/processed_reviews.csv")


@st.cache_resource
def load_model():
    model = joblib.load("models/sentiment_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    return model, vectorizer


df = load_data()
model, vectorizer = load_model()


# ---------------- TOP NAVIGATION ----------------

st.markdown("""
<style>
[data-testid="stSidebar"] {
    display: none;
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1400px;
}

.top-brand {
    font-size: 27px;
    font-weight: 800;
    color: #1ED760;
}

.top-info {
    color: #AAB9AD;
    font-size: 13px;
    text-align: right;
}

div[role="radiogroup"] {
    display: flex;
    flex-direction: row;
    gap: 8px;
    flex-wrap: wrap;
}

div[role="radiogroup"] label {
    background: #202A22;
    border: 1px solid #344538;
    padding: 9px 17px;
    border-radius: 9px;
}

div[role="radiogroup"] label:has(input:checked) {
    background: #25432D;
    border-color: #1ED760;
}

div[role="radiogroup"] label p {
    font-size: 13px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

brand, info = st.columns([2, 1])

with brand:
    st.markdown(
        '<div class="top-brand">🎧 AppReview AI</div>',
        unsafe_allow_html=True
    )

with info:
    st.markdown(
        f'<div class="top-info">NLP ANALYTICS<br>'
        f'{len(df):,} Spotify Reviews</div>',
        unsafe_allow_html=True
    )

st.markdown("---")

page = st.radio(
    "Navigation",
    [
        "Dashboard",
        "Sentiment Analyzer",
        "Topic Modeling",
        "N-Gram Analysis",
        "Review Explorer"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("---")


# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.subheader("Customer Intelligence Overview")

    total = len(df)
    positive = (df["sentiment"] == "Positive").sum()
    negative = (df["sentiment"] == "Negative").sum()
    neutral = (df["sentiment"] == "Neutral").sum()

    metrics = [
        ("TOTAL REVIEWS", total, "All collected reviews"),
        ("POSITIVE", positive, "72.5% of reviews"),
        ("NEGATIVE", negative, "21.8% of reviews"),
        ("NEUTRAL", neutral, "5.7% of reviews")
    ]

    cols = st.columns(4)

    for col, (label, value, description) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value:,}</div>
                <div style="color:#1ED760;font-size:12px;margin-top:6px;">
                    {description}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns(2)

    with left:
        st.markdown("### Sentiment Distribution")

        sentiment_counts = (
            df["sentiment"].value_counts()
            .reindex(["Positive", "Negative", "Neutral"], fill_value=0)
            .rename_axis("Sentiment")
            .reset_index(name="Reviews")
        )

        fig = px.pie(
            sentiment_counts,
            names="Sentiment",
            values="Reviews",
            hole=0.65,
            color="Sentiment",
            color_discrete_map={
                "Positive": "#1ED760",
                "Negative": "#F06464",
                "Neutral": "#E5B84B"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=20, b=20, l=10, r=10),
            legend_title=""
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Rating Distribution")

        rating_counts = (
            df["rating"].value_counts()
            .sort_index()
            .rename_axis("Rating")
            .reset_index(name="Reviews")
        )

        fig = px.bar(
            rating_counts,
            x="Rating",
            y="Reviews",
            color="Rating",
            color_continuous_scale=["#315E3E", "#1ED760"],
            text="Reviews"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            margin=dict(t=20, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### Machine Learning Performance")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">MODEL ACCURACY</div>
            <div class="metric-value metric-accent">78.45%</div>
            <p>TF-IDF + Multinomial Naive Bayes</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">TEST DATASET</div>
            <div class="metric-value">283</div>
            <p>Held-out reviews used for evaluation</p>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Accuracy is from the measured model evaluation. Sentiment labels are derived from star ratings.")


# ---------------- SENTIMENT ANALYZER ----------------
elif page == "Sentiment Analyzer":

    st.subheader("AI Sentiment Analyzer")
    st.write("Enter a customer review to predict its sentiment.")

    review = st.text_area(
        "CUSTOMER REVIEW",
        placeholder="Example: Spotify has amazing music but too many advertisements...",
        height=150
    )

    if st.button("Analyze Review", use_container_width=True):

        if review.strip():

            cleaned = clean_text(review)

            if not cleaned.strip():
                st.warning("Please enter a review containing meaningful text.")
            else:
                transformed = vectorizer.transform([cleaned])
                prediction = model.predict(transformed)[0]
                probabilities = model.predict_proba(transformed)[0]

                confidence = max(probabilities) * 100

                st.markdown("---")
                st.markdown("### Prediction Result")

                if prediction == "Positive":
                    st.success("😊 Positive Sentiment")
                else:
                    st.error("😞 Negative Sentiment")

                c1, c2 = st.columns(2)

                with c1:
                    st.metric("Predicted Sentiment", prediction)

                with c2:
                    st.metric("Prediction Confidence", f"{confidence:.2f}%")

                st.caption(
                    "Confidence is the model's estimated class probability, "
                    "not a guarantee that the prediction is correct."
                )

        else:
            st.warning("Please enter a review first.")


# ---------------- TOPIC MODELING ----------------
elif page == "Topic Modeling":

    st.subheader("Topic Intelligence")
    st.write("Explore themes discovered in Spotify customer reviews.")

    st.markdown("### LDA – Latent Dirichlet Allocation")

    lda_topics = {
        "Topic 1 – Music & Playlists":
            ["good", "app", "songs", "great", "song", "playlist", "amazing"],
        "Topic 2 – Listening Experience":
            ["music", "app", "best", "love", "spotify", "nice", "listening"],
        "Topic 3 – Ads & Premium":
            ["ads", "premium", "spotify", "app", "song", "listen"]
    }

    for topic, words in lda_topics.items():
        with st.expander(topic):
            st.write("  •  ".join(words))

    st.markdown("---")
    st.markdown("### LSA – Latent Semantic Analysis")

    lsa_topics = {
        "Topic 1": ["good", "app", "music", "best", "ads", "love", "song"],
        "Topic 2": ["best", "app", "music", "love", "nice", "song", "spotify"],
        "Topic 3": ["love", "nice", "app", "ads", "great", "spotify", "songs"]
    }

    for topic, words in lsa_topics.items():
        st.markdown(f"**{topic}**")
        st.write("  •  ".join(words))

    st.info("The displayed keywords are from your previously generated LDA and LSA results.")


# ---------------- N-GRAM ANALYSIS ----------------
elif page == "N-Gram Analysis":

    st.subheader("N-Gram Explorer")
    st.write("Discover frequently occurring words and phrases.")

    ngram_choice = st.selectbox(
        "SELECT N-GRAM TYPE",
        ["Unigram", "Bigram", "Trigram"]
    )

    n = {
        "Unigram": 1,
        "Bigram": 2,
        "Trigram": 3
    }[ngram_choice]

    text = " ".join(
        df["cleaned_review"].dropna().astype(str)
    )

    if not text.strip():
        st.warning("No processed reviews are available.")
    else:
        ngram_vectorizer = CountVectorizer(
            ngram_range=(n, n),
            max_features=15,
            token_pattern=r"(?u)\b\w+\b"
        )

        matrix = ngram_vectorizer.fit_transform([text])

        words = ngram_vectorizer.get_feature_names_out()
        counts = matrix.toarray()[0]

        ngram_df = pd.DataFrame({
            "Phrase": words,
            "Frequency": counts
        }).sort_values("Frequency", ascending=False)

        fig = px.bar(
            ngram_df,
            x="Frequency",
            y="Phrase",
            orientation="h",
            text="Frequency",
            color="Frequency",
            color_continuous_scale=["#315E3E", "#1ED760"]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig, use_container_width=True)


# ---------------- REVIEW EXPLORER ----------------
elif page == "Review Explorer":

    st.subheader("Customer Feedback Explorer")
    st.write("Search and explore actual Spotify reviews.")

    c1, c2 = st.columns([2, 1])

    with c1:
        search = st.text_input(
            "Search reviews",
            placeholder="Search words such as ads, music, premium..."
        )

    with c2:
        sentiment_filter = st.selectbox(
            "Sentiment",
            ["All", "Positive", "Negative", "Neutral"]
        )

    filtered = df.copy()

    if sentiment_filter != "All":
        filtered = filtered[
            filtered["sentiment"] == sentiment_filter
        ]

    if search:
        filtered = filtered[
            filtered["review"].str.contains(
                search, case=False, na=False
            )
        ]

    st.markdown(f"**{len(filtered):,} reviews found**")
    st.markdown("---")

    if filtered.empty:
        st.info("No matching reviews found.")
    else:
        for _, row in filtered.head(30).iterrows():

            sentiment = row["sentiment"]

            if sentiment == "Positive":
                color = "#1ED760"
                emoji = "😊"
            elif sentiment == "Negative":
                color = "#F06464"
                emoji = "😞"
            else:
                color = "#E5B84B"
                emoji = "😐"

            st.markdown(f"""
            <div class="review-card">
                <div style="display:flex;justify-content:space-between;">
                    <span style="color:#F4F7F4;font-weight:600;">
                        ⭐ {row['rating']} / 5
                    </span>
                    <span style="color:{color};font-weight:600;">
                        {emoji} {sentiment}
                    </span>
                </div>
                <p style="margin-top:12px;color:#D1DAD3;">
                    {row['review']}
                </p>
            </div>
            """, unsafe_allow_html=True)

        if len(filtered) > 30:
            st.caption("Showing the first 30 matching reviews.")

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#849488;font-size:12px;'>"
    "AppReview AI · NLP Customer Sentiment Analytics · Spotify Reviews"
    "</p>",
    unsafe_allow_html=True
)
