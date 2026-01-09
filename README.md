AI Resume Screening System

An AI-powered resume screening system that classifies resumes into broad job domains using Natural Language Processing (NLP) and Machine Learning.
The project also includes an interactive Streamlit web app for real-time resume classification.

Features

-Resume text preprocessing using NLP techniques
-TF-IDF feature extraction with n-grams
-SVM-based multi-class classification
-Category reduction to handle real-world class imbalance
-Interactive Streamlit web application
-Model persistence using joblib

Problem Statement

Manual resume screening is time-consuming and inefficient.
This project automates the initial screening process by predicting the job domain of a resume based on its content, similar to how real-world Applicant Tracking Systems (ATS) work.

Tech Stack

-Programming Language: Python
-NLP: NLTK
-Machine Learning: Scikit-learn (TF-IDF, SVM)
-Web App: Streamlit
-Data Handling: Pandas, NumPy

Job Domains Classified

The original dataset contained 24 highly overlapping job roles.
To improve robustness and realism, categories were grouped into 9 broad job domains:

IT
Finance
Sales
HR
Healthcare
Data
Education
Legal
Other

Results

Accuracy: ~76%
Weighted F1-score: ~0.76
Strong performance on an imbalanced, real-world resume dataset
This performance is achieved using classical ML techniques without deep learning, ensuring interpretability and efficiency.

How It Works

Resume text is cleaned (lowercasing, punctuation removal, stopword removal, stemming)
Text is converted into numerical features using TF-IDF
A Linear Support Vector Machine (SVM) predicts the job domain
The trained model is used inside a Streamlit app for live predictions

How to Run Locally

Clone the repository
git clone https://github.com/Keertan06/ai-resume-screening.git
cd ai-resume-screening

Install dependencies
pip install -r requirements.txt

Download Dataset
The dataset is not included due to size limits.

Download from Kaggle:
https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset

Place the CSV file here:
data/resume.csv

Train the model
python resume_classifier.py

Run the Streamlit app
streamlit run app.py


The app will open at:

http://localhost:8501

📂 Project Structure
ai-resume-screening/
│── app.py
│── resume_classifier.py
│── requirements.txt
│── README.md
│── data/
│   └── resume.csv   (not tracked in GitHub)

Resume Description (You Can Use This)
Built an AI-powered resume screening system using NLP and SVM classification to group resumes into broad job domains, achieving ~76% accuracy on real-world resume data. Deployed the model using Streamlit for real-time predictions.

Future Improvements
PDF resume upload support
Prediction confidence scores
Online deployment using Streamlit Cloud
Hyperparameter tuning
Deep learning-based text embeddings

Author

Keertan Kumar
GitHub: https://github.com/Keertan06

If you like this project

Give it a ⭐ on GitHub — it really helps!
