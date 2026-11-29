
from functools import lru_cache

from langchain_community.vectorstores import FAISS

from src.vector_store import (
    create_embeddings,
    VECTOR_STORE_DIR
)


@lru_cache(maxsize=1)
def load_vector_store():

    embeddings = create_embeddings()

    vector_store = FAISS.load_local(
        str(VECTOR_STORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store


def retrieve_documents(question: str, k: int = 3):

    if not question or not question.strip():
        return []

    if k < 1:
        raise ValueError("k must be greater than zero.")

    vector_store = load_vector_store()

    results = vector_store.similarity_search(
        query=question,
        k=k
    )

    return results


if __name__ == "__main__":

    question = "What is the warranty period for Dell laptops?"

    documents = retrieve_documents(question)

    print("\nCUSTOMER QUESTION:")
    print(question)

    print("\nRETRIEVED DOCUMENTS:")

    for index, document in enumerate(documents, start=1):

        print(f"\nDocument {index}:")
        print(document.page_content)

        print("\nMetadata:")
        print(document.metadata)
