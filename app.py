import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PAGE CONFIGURATION

st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# CUSTOM CSS

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: white;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    color: #BBBBBB;
    margin-bottom: 30px;
}

.response-box {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 12px;
    color: white;
    font-size: 20px;
    margin-top: 20px;
    border-left: 5px solid #4CAF50;
}

.stButton > button {
    width: 100%;
    background-color: #4CAF50;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 50px;
    border: none;
}

.stButton > button:hover {
    background-color: #45a049;
}

</style>
""", unsafe_allow_html=True)

# TITLE

st.markdown(
    '<div class="title">🤖 AI FAQ Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Ask questions and get intelligent answers instantly</div>',
    unsafe_allow_html=True
)
# LOAD FAQ DATA

data = pd.read_csv("faq.csv")

questions = data["question"]
answers = data["answer"]

# NLP VECTORIZATION


vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(questions)


# USER INPUT

user_question = st.text_input("Ask Your Question")


# ASK BUTTON

if st.button("Ask Question"):

    if user_question.strip() == "":
        st.warning("Please enter a question")

    else:

        try:

            # Convert user question into vector
            user_vec = vectorizer.transform([user_question])

            # Calculate similarity
            similarity = cosine_similarity(user_vec, X)

            # Find best matching FAQ
            index = similarity.argmax()

            # Get answer
            best_answer = answers[index]

            # Show Answer
            st.success("Answer Found ✅")

            st.markdown(
                f'<div class="response-box">{best_answer}</div>',
                unsafe_allow_html=True
            )

        except Exception as e:

            st.error("Something went wrong ❌")
            st.write(e)