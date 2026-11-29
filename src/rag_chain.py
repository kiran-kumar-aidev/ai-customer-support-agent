
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

from src.retriever import retrieve_documents


load_dotenv()


# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# Prompt to rewrite follow-up questions
question_rewrite_prompt = ChatPromptTemplate.from_template(
    """
You are a customer support query rewriting assistant.

Your task is to rewrite the latest customer question
as a standalone question using the conversation history.

RULES:
1. Use conversation history to understand references.
2. Resolve words such as "it", "its", "that product",
   and "this order".
3. Preserve the customer's original meaning.
4. If the question is already clear, return it unchanged.
5. Do not answer the question.
6. Return only the rewritten question.

CONVERSATION HISTORY:
{chat_history}

LATEST CUSTOMER QUESTION:
{question}

STANDALONE QUESTION:
"""
)


# Customer support prompt
rag_prompt = ChatPromptTemplate.from_template(
    """
You are ShopEasy's helpful customer support assistant.

Answer the customer's question using ONLY the
information provided in the retrieved context.

RULES:
1. Use the retrieved context to answer.
2. Do not invent product details or company policies.
3. If the answer is not available in the context,
   clearly inform the customer.
4. Be polite, clear and concise.
5. Do not expose internal technical details.

RETRIEVED CONTEXT:
{context}

CUSTOMER QUESTION:
{question}

CUSTOMER SUPPORT ANSWER:
"""
)


def rewrite_question(question, chat_history=None):

    # No history: use the original question
    if not chat_history:
        return question

    # Convert conversation history into text
    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in chat_history
    )

    # Rewrite the follow-up question
    messages = question_rewrite_prompt.format_messages(
        chat_history=history_text,
        question=question
    )

    response = llm.invoke(messages)

    return response.content.strip() or question


def generate_rag_response(question, chat_history=None):

    chat_history = chat_history or []

    # Step 1: Rewrite question using conversation history
    standalone_question = rewrite_question(
        question,
        chat_history
    )

    # Step 2: Retrieve relevant documents
    documents = retrieve_documents(standalone_question)

    # Step 3: Handle empty retrieval results
    if not documents:
        return {
            "question": question,
            "standalone_question": standalone_question,
            "answer": (
                "I'm sorry, I couldn't find relevant information "
                "to answer your question. I'll need assistance "
                "from our support team."
            ),
            "sources": []
        }

    # Step 4: Combine retrieved context
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Step 5: Prepare prompt
    messages = rag_prompt.format_messages(
        context=context,
        question=standalone_question
    )

    # Step 6: Generate answer
    response = llm.invoke(messages)

    return {
        "question": question,
        "standalone_question": standalone_question,
        "answer": response.content,
        "sources": [
            document.metadata
            for document in documents
        ]
    }


if __name__ == "__main__":

    question = "What is the warranty period for Dell laptops?"

    result = generate_rag_response(question)

    print("\nCUSTOMER QUESTION:")
    print(result["question"])

    print("\nSTANDALONE QUESTION:")
    print(result["standalone_question"])

    print("\nAI CUSTOMER SUPPORT ANSWER:")
    print(result["answer"])

    print("\nRETRIEVED SOURCES:")

    for source in result["sources"]:
        print(source)
