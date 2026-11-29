
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv


load_dotenv()


# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# Intent classification prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an intent classification assistant
        for ShopEasy customer support.

        Classify the customer's latest question into
        exactly one of these intents:

        1. knowledge_search
        2. order_status
        3. calculation
        4. human_support

        Consider the conversation history when
        understanding follow-up questions.

        Intent guidelines:

        knowledge_search:
        Questions about products, prices, features,
        warranty, delivery, returns and company FAQs.

        order_status:
        Questions about existing orders, shipment,
        tracking and delivery status.

        calculation:
        Mathematical calculations involving prices,
        quantities, discounts and totals.

        human_support:
        Damaged products, complaints, unresolved issues,
        or requests to speak with a human representative.

        Return only the intent name.
        Do not provide explanations.
        """
    ),
    (
        "human",
        """
        Conversation History:
        {chat_history}

        Latest Customer Question:
        {question}
        """
    )
])


def detect_intent(question: str, chat_history=None) -> str:

    chat_history = chat_history or []

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in chat_history
    )

    chain = prompt | llm

    response = chain.invoke({
        "question": question,
        "chat_history": history_text
    })

    intent = response.content.strip().lower()

    # Validate returned intent
    allowed_intents = {
        "knowledge_search",
        "order_status",
        "calculation",
        "human_support"
    }

    if intent not in allowed_intents:
        return "human_support"

    return intent


if __name__ == "__main__":

    test_questions = [
        "What is the warranty period for Dell laptops?",
        "Where is my order ORD1001?",
        "What is the total price of two laptops costing 55000 each?",
        "I received a damaged product. I need help."
    ]

    for question in test_questions:

        intent = detect_intent(question, [])

        print("\nQuestion:", question)
        print("Detected Intent:", intent)
