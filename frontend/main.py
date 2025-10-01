import streamlit as st
import requests

st.set_page_config(page_title="Smart Interview Prep Bot", layout="wide")
st.title("🤖 Smart Interview Prep Bot")

# --- Resume Upload ---
st.header("📄 Upload Your Resume")
uploaded_file = st.file_uploader("Upload your PDF/DOCX", type=["pdf", "docx"])
if uploaded_file:
    if st.button("Analyze Resume"):
        files = {"file": uploaded_file.getvalue()}
        response = requests.post("http://backend:8000/resume/parse", files={"file": uploaded_file})
        st.json(response.json())

# --- Mock Interview ---
st.header("🎤 Mock Interview")
user_question = st.text_input("Ask a question or start mock interview")
if st.button("Submit Question"):
    response = requests.post("http://backend:8000/interview/ask", json={"question": user_question})
    st.write("🤖 Bot:", response.json().get("answer"))

# --- Career Path ---
st.header("🛣 Career Path Recommendations")
if st.button("Get Recommendations"):
    response = requests.get("http://backend:8000/career/recommend")
    st.json(response.json())
 