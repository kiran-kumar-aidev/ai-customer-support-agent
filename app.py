
import streamlit as st
import uuid

from src.graph import build_support_graph


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="ShopEasy AI Customer Support",
    page_icon="🛍️",
    layout="centered"
)


# --------------------------------------------------
# 2. Initialize Support Graph
# --------------------------------------------------

@st.cache_resource
def get_support_graph():
    return build_support_graph()


support_graph = get_support_graph()


# --------------------------------------------------
# 3. Initialize Session State
# --------------------------------------------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# 4. Page Header
# --------------------------------------------------

st.title("🛍️ ShopEasy AI Customer Support")

st.caption(
    "Your AI-powered assistant for product information, "
    "order tracking and customer support."
)


# --------------------------------------------------
# 5. Display Conversation History
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# --------------------------------------------------
# 6. Customer Input
# --------------------------------------------------

question = st.chat_input(
    "How can I help you today?"
)


# --------------------------------------------------
# 7. Process Customer Query
# --------------------------------------------------

if question:

    # Display customer message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Execute LangGraph workflow
    with st.chat_message("assistant"):

        with st.spinner("ShopEasy assistant is processing..."):

            config = {
                "configurable": {
                    "thread_id": st.session_state.thread_id
                }
            }

            try:

                result = support_graph.invoke(
                    {
                        "question": question
                    },
                    config=config
                )

                structured_response = result[
                    "structured_response"
                ]

                answer = structured_response["answer"]

                st.markdown(answer)

                # Display additional response information
                with st.expander("Response Details"):

                    st.write(
                        "**Detected Intent:**",
                        structured_response["intent"]
                    )

                    st.write(
                        "**Resolved:**",
                        structured_response["resolved"]
                    )

                    st.write(
                        "**Human Escalation Required:**",
                        structured_response["escalation_required"]
                    )

                    if structured_response.get("escalation_reason"):

                        st.write(
                            "**Escalation Reason:**",
                            structured_response["escalation_reason"]
                        )

                    if structured_response.get("tool_used"):

                        st.write(
                            "**Tool Used:**",
                            structured_response["tool_used"]
                        )

                    sources = structured_response.get("sources", [])

                    if sources:

                        st.write("**Knowledge Sources:**")

                        for source in sources:
                            st.json(source)

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as error:

                error_message = (
                    "Sorry, something went wrong while processing "
                    "your request. Please try again."
                )

                st.error(error_message)

                print("Application Error:", error)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message
                })


# --------------------------------------------------
# 8. Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("ShopEasy Support")

    st.write(
        "Ask me about products, delivery, returns, "
        "refunds, orders and calculations."
    )

    st.divider()

    if st.button("Start New Conversation"):

        st.session_state.thread_id = str(uuid.uuid4())

        st.session_state.messages = []

        st.rerun()
