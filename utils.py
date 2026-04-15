from github import Github
from dotenv import load_dotenv
import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()


def fetch_repo_files(repo_url):
    token = os.getenv("GITHUB_TOKEN")
    g = Github(token)

    repo_name = repo_url.replace("https://github.com/", "")
    repo = g.get_repo(repo_name)

    contents = repo.get_contents("")
    all_text = ""

    while contents:
        file_content = contents.pop(0)

        if file_content.type == "dir":
            contents.extend(repo.get_contents(file_content.path))
        else:
            if file_content.name.endswith((".py", ".js", ".ts", ".md")):
                try:
                    content = file_content.decoded_content.decode("utf-8")
                    all_text += f"\n\nFILE: {file_content.path}\n{content}"
                except:
                    pass

    return all_text


def create_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=300
    )
    return splitter.split_text(text)


def search_similar_chunks(chunks, query, top_k=3):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(chunks + [query])

    similarities = cosine_similarity(
        vectors[-1], vectors[:-1]
    ).flatten()

    top_indices = similarities.argsort()[-top_k:][::-1]

    return [chunks[i] for i in top_indices]