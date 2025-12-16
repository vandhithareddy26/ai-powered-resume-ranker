
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Powered Resume Ranker")

st.title("📄 AI Powered Resume Ranker")
st.write("Upload resumes and rank them based on job description similarity")

job_desc = st.text_area("Enter Job Description")

uploaded_files = st.file_uploader(
    "Upload Resumes (TXT files only)",
    type=["txt"],
    accept_multiple_files=True
)

if st.button("Rank Resumes"):
    if job_desc.strip() == "" or not uploaded_files:
        st.warning("Please provide job description and resumes")
    else:
        resumes = []
        names = []

        for file in uploaded_files:
            resumes.append(file.read().decode("utf-8"))
            names.append(file.name)

        documents = [job_desc] + resumes

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)

        scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]

        results = pd.DataFrame({
            "Resume": names,
            "Score": scores
        }).sort_values(by="Score", ascending=False)

        st.success("Resume Ranking Results")
        st.dataframe(results)
