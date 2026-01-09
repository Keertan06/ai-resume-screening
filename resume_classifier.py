import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import LinearSVC

# ---------------------------
# Load Dataset
# ---------------------------
df = pd.read_csv("data/resume.csv")

print("Dataset loaded successfully!")
print("Original shape:", df.shape)

# ---------------------------
# Select required columns
# ---------------------------
df = df[['Resume_str', 'Category']]
df.dropna(inplace=True)

print("\nBEFORE mapping categories:")
print(df['Category'].value_counts().head(15))

# ---------------------------
# CATEGORY REDUCTION (OPTION 1)
# ---------------------------
category_mapping = {
    'ACCOUNTANT': 'FINANCE',
    'FINANCE': 'FINANCE',
    'BANKING': 'FINANCE',

    'HR': 'HR',
    'PUBLIC-RELATIONS': 'HR',

    'INFORMATION-TECHNOLOGY': 'IT',
    'ENGINEERING': 'IT',

    'DIGITAL-MEDIA': 'DATA',

    'SALES': 'SALES',
    'BUSINESS-DEVELOPMENT': 'SALES',

    'TEACHER': 'EDUCATION',

    'HEALTHCARE': 'HEALTHCARE',
    'FITNESS': 'HEALTHCARE',

    'ADVOCATE': 'LEGAL',

    'AGRICULTURE': 'OTHER',
    'AUTOMOBILE': 'OTHER',
    'APPAREL': 'OTHER',
    'ARTS': 'OTHER',
    'AVIATION': 'OTHER',
    'BPO': 'OTHER',
    'CHEF': 'OTHER',
    'CONSTRUCTION': 'OTHER',
    'CONSULTANT': 'OTHER',
    'DESIGNER': 'OTHER'
}

df['Category'] = df['Category'].map(category_mapping)
df.dropna(inplace=True)

print("\nAFTER mapping categories:")
print(df['Category'].value_counts())

# ---------------------------
# NLP Setup
# ---------------------------
nltk.download('stopwords')

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# ---------------------------
# Text Cleaning Function
# ---------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = text.split()
    tokens = [ps.stem(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

print("\nCleaning resume text...")
df['cleaned_resume'] = df['Resume_str'].apply(clean_text)

# ---------------------------
# Features & Labels
# ---------------------------
X = df['cleaned_resume']
y = df['Category']

# ---------------------------
# TF-IDF Vectorization
# ---------------------------
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_tfidf = tfidf.fit_transform(X)

# ---------------------------
# Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------
# Model Training
# ---------------------------
model = LinearSVC(class_weight='balanced', C=0.5)
model.fit(X_train, y_train)

# ---------------------------
# Evaluation
# ---------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

# ---------------------------
# Save Model & Vectorizer
# ---------------------------
joblib.dump(model, "resume_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")

# ---------------------------
# Prediction Function
# ---------------------------
def predict_role(resume_text):
    cleaned = clean_text(resume_text)
    vectorized = tfidf.transform([cleaned])
    return model.predict(vectorized)[0]

# ---------------------------
# Test with New Resume
# ---------------------------
sample_resume = """
Experienced data scientist skilled in Python, machine learning,
data analysis, pandas, numpy, deep learning, and SQL.
"""

print("\nPredicted Job Role:", predict_role(sample_resume))
