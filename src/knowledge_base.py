
import json
from pathlib import Path

from langchain_core.documents import Document


# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Knowledge base directory
DATA_DIR = BASE_DIR / "data"


def load_json_file(file_name):

    file_path = DATA_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Knowledge base file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_product_documents():

    products = load_json_file("products.json")

    documents = []

    for product in products:

        content = f"""
Product Name: {product['product_name']}
Product ID: {product['product_id']}
Category: {product['category']}
Price: ₹{product['price']}
Description: {product['description']}
Specifications: {json.dumps(product['specifications'])}
Warranty: {product['warranty']}
"""

        document = Document(
            page_content=content.strip(),
            metadata={
                "source": "products",
                "product_id": product["product_id"],
                "category": product["category"]
            }
        )

        documents.append(document)

    return documents


def load_faq_documents():

    faqs = load_json_file("faqs.json")

    documents = []

    for faq in faqs:

        content = f"""
FAQ Category: {faq['category']}
Question: {faq['question']}
Answer: {faq['answer']}
Keywords: {', '.join(faq['keywords'])}
"""

        document = Document(
            page_content=content.strip(),
            metadata={
                "source": "faqs",
                "faq_id": faq["faq_id"],
                "category": faq["category"]
            }
        )

        documents.append(document)

    return documents


def load_knowledge_base():

    product_documents = load_product_documents()

    faq_documents = load_faq_documents()

    all_documents = product_documents + faq_documents

    return all_documents


if __name__ == "__main__":

    documents = load_knowledge_base()

    print("\nKNOWLEDGE BASE LOADED SUCCESSFULLY")

    print(f"\nTotal documents: {len(documents)}")

    print("\nDocument breakdown:")

    product_count = sum(
        1 for doc in documents
        if doc.metadata["source"] == "products"
    )

    faq_count = sum(
        1 for doc in documents
        if doc.metadata["source"] == "faqs"
    )

    print(f"Product documents: {product_count}")
    print(f"FAQ documents: {faq_count}")

    print("\nSample document:")

    print(documents[0].page_content)

    print("\nMetadata:")
    print(documents[0].metadata)
