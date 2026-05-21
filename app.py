import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page Config
st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Title
# Custom UI
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
    }

    .title {
        text-align: center;
        font-size: 42px;
        font-weight: bold;
        color: white;
    }

    .subtitle {
        text-align: center;
        color: #BBBBBB;
        margin-bottom: 30px;
    }

    .response-box {
        background-color: #1E1E1E;
        padding: 20px;
        border-radius: 10px;
        color: white;
        font-size: 18px;
        margin-top: 20px;
    }

    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 45px;
        font-size: 18px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="title">🤖 AI FAQ Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions and get intelligent answers instantly</div>',
    unsafe_allow_html=True
)

# Load FAQ Data
data = pd.read_csv("faq.csv")

questions = data['question']
answers = data['answer']

# Convert text into vectors
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(questions)

# User Input
user_question = st.text_input("Ask Your Question")

# Chatbot Logic
if user_question:

    user_vec = vectorizer.transform([user_question])

    similarity = cosine_similarity(user_vec, X)

    index = similarity.argmax()

    answer = answers[index]

    st.success("Bot Response ✅")

st.markdown(
    f'<div class="response-box">{answer}</div>',
    unsafe_allow_html=True
)