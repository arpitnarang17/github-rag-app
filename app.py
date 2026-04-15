import streamlit as st
from dotenv import load_dotenv
from utils import fetch_repo_files, create_chunks, search_similar_chunks
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="GitHub RAG App")
st.title("💬 Talk to GitHub Repo")

repo_url = st.text_input("Enter GitHub Repo URL")

if repo_url:
    with st.spinner("Fetching repo and processing files..."):
        repo_text = fetch_repo_files(repo_url)
        chunks = create_chunks(repo_text)

    st.success("Repo indexed successfully ✅")

    question = st.text_input("Ask question about repo")

    if question:
        context_chunks = search_similar_chunks(chunks, question)
        context = "\n".join(context_chunks)

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            temperature=0.3
        )

        prompt = f"""
        You are a senior software engineer.
        Answer based only on the repository context.

        Context:
        {context}

        Question:
        {question}
        """

        response = llm.invoke(prompt)
        st.write(response.content)