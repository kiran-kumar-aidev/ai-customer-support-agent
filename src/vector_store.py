
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.knowledge_base import load_knowledge_base


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_STORE_DIR = BASE_DIR / "vector_store"


# Embedding model
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def create_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


def build_vector_store():

    # Step 1: Load knowledge base documents
    documents = load_knowledge_base()

    print(f"Loaded documents: {len(documents)}")

    # Step 2: Split documents into chunks
    chunks = split_documents(documents)

    print(f"Generated chunks: {len(chunks)}")

    # Step 3: Initialize embedding model
    embeddings = create_embeddings()

    # Step 4: Generate embeddings and store in FAISS
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Step 5: Save vector store locally
    VECTOR_STORE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(str(VECTOR_STORE_DIR))

    print("\nFAISS vector store created successfully!")

    return vector_store


if __name__ == "__main__":

    vector_store = build_vector_store()

    print("\nVector Store Details:")

    print(f"Total vectors: {vector_store.index.ntotal}")

    print(f"Embedding dimensions: {vector_store.index.d}")
