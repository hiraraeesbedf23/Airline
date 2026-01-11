import streamlit as st
import joblib
import re
import nltk
import os

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ---------------- SAFE NLTK DOWNLOAD ---------------- #
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# ---------------- SAFE MODEL LOADING ---------------- #
MODEL_PATH = "airline_sentiment_model.pkl"
VECTORIZER_PATH = "airline_tfidf_vectorizer.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    st.error("❌ Model or Vectorizer file not found.")
    st.stop()

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# ---------------- TEXT PREPROCESSING ---------------- #
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

# ---------------- SENTIMENT PREDICTION ---------------- #
def predict_sentiment(text):
    cleaned_text = preprocess_text(text)

    if cleaned_text.strip() == "":
        return None, None

    vector = vectorizer.transform([cleaned_text])

    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]

    if prediction == 1:
        return "Positive 😊", probabilities[1]
    else:
        return "Negative 😠", probabilities[0]

# ---------------- STREAMLIT UI ---------------- #
st.set_page_config(
    page_title="Airline Sentiment Analysis",
    page_icon="✈️",
    layout="centered"
)

st.title("✈️ Airline Sentiment Analysis")
st.markdown("### Real-time sentiment prediction for airline tweets")

user_input = st.text_area(
    "✍️ Enter Tweet Text:",
    height=150,
    placeholder="Example: Flight was delayed and customer service was terrible."
)

if st.button("🔍 Analyze Sentiment"):
    sentiment, confidence = predict_sentiment(user_input)

    if sentiment is None:
        st.warning("⚠️ Please enter valid text.")
    else:
        if sentiment.startswith("Positive"):
            st.success(f"**Sentiment:** {sentiment}")
        else:
            st.error(f"**Sentiment:** {sentiment}")

        st.info(f"**Confidence:** {confidence * 100:.2f}%")

# ---------------- SIDEBAR ---------------- #
st.sidebar.title("📊 Project Details")
st.sidebar.write("""
**Dataset:** Twitter US Airline Sentiment
**Model:** Logistic Regression
**Vectorizer:** TF-IDF

### Features:
✔ Error-safe loading
✔ Input validation
✔ Real-time prediction
✔ Confidence score
✔ Final-year ready
""")

st.sidebar.markdown("---")
st.sidebar.write("👩‍🎓 Machine Learning Project")

