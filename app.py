import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="AI Resume Screening App",
    page_icon="📄",
    layout="centered"
)

st.title("📄 AI Resume Screening System")
st.write("Predict the job domain of a resume using NLP & Machine Learning")

# ---------------------------
# Load resources
# ---------------------------
@st.cache_resource
def load_resources():
    model = joblib.load("resume_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, tfidf = load_resources()

# ---------------------------
# NLP Setup
# ---------------------------
nltk.download('stopwords')
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = text.split()
    tokens = [ps.stem(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# ---------------------------
# UI Input
# ---------------------------
st.subheader("📌 Paste Resume Text Below")

resume_text = st.text_area(
    "Resume Content",
    height=250,
    placeholder="Paste the resume text here..."
)

# ---------------------------
# Prediction
# ---------------------------
if st.button("🔍 Predict Job Domain"):
    if resume_text.strip() == "":
        st.warning("Please paste resume text before predicting.")
    else:
        cleaned = clean_text(resume_text)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        st.success(f"✅ Predicted Job Domain: **{prediction}**")

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.caption("Built using Python, NLP, TF-IDF & SVM")
