import os
from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DATA_DIR = Path('data')
INDEX_DIR = Path('index')

def load_pdfs(pdf_dir: Path):
    docs = []
    for p in sorted(pdf_dir.glob('*.pdf')):
        loader = PyPDFLoader(str(p))
        docs.extend(loader.load())  # one Document per page w/ metadata
    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(docs)

def build_and_save_index(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = FAISS.from_documents(chunks, embeddings)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectordb.save_local(str(INDEX_DIR))
    print(f"Saved FAISS index to: {INDEX_DIR.resolve()}")

if __name__ == "__main__":
    if not DATA_DIR.exists():
        raise FileNotFoundError("data/ directory not found. Please create it and add a few PDFs.")
    docs = load_pdfs(DATA_DIR)
    if not docs:
        raise ValueError("No PDFs found in data/. Add at least one PDF to proceed.")
    chunks = split_docs(docs)
    build_and_save_index(chunks)
    print(f"Indexed {len(chunks)} chunks from {len(docs)} pages.")
