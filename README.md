# ShopEasy – AI Customer Support Agent

An AI-powered customer support application built using Python, LangChain, LangGraph, Groq LLM, FAISS, and Streamlit.

The application helps customers get product information, check order status, perform basic calculations, and escalate unresolved issues to human support.

## 1. Project Overview

The ShopEasy AI Customer Support Agent uses an intent-based workflow to understand customer queries and select the appropriate action.

It combines Retrieval-Augmented Generation (RAG), tool execution, conversation memory, and structured responses.

## System Architecture

![ShopEasy AI Customer Support Architecture](docs/architecture.png)

### Key Features

- **Product and FAQ Search:** Retrieves relevant information from the knowledge base using FAISS.
- **RAG-based Responses:** Uses Groq LLM to generate answers grounded in retrieved information.
- **Context-Aware Conversations:** Uses conversation history to understand follow-up questions.
- **Order Status:** Retrieves order information using an order ID.
- **Calculator Tool:** Performs basic mathematical calculations.
- **Human Escalation:** Routes complaints and unresolved knowledge queries to a simulated human-support flow.
- **Structured Responses:** Uses Pydantic to return consistent response fields.
- **Streamlit UI:** Provides a simple conversational interface.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| LangChain | LLM integration and RAG components |
| LangGraph | Agent workflow orchestration |
| Groq | LLM inference |
| BAAI/bge-small-en-v1.5 | Text embeddings |
| Sentence Transformers | Local embedding generation |
| FAISS | Vector storage and similarity search |
| Pydantic | Structured response validation |
| Streamlit | Customer-facing interface |

## 3. Project Architecture

Customer Query  
↓  
Streamlit Application  
↓  
LangGraph Workflow  
↓  
Intent Classification  
↓  
Conditional Routing

Depending on the detected intent:

1. Knowledge Search → FAISS Retrieval → Groq Response
2. Order Status → Order Lookup Tool
3. Calculation → Calculator Tool
4. Human Support → Escalation Response

↓  
Response Formatter  
↓  
Structured Customer Response  
↓  
Conversation Memory

## 4. Project Structure

```text
ai-customer-support-agent/
│
├── data/
│   ├── products.json
│   ├── faqs.json
│   └── orders.json
│
├── src/
│   ├── __init__.py
│   ├── agent_state.py
│   ├── graph.py
│   ├── intent_classifier.py
│   ├── knowledge_base.py
│   ├── rag_chain.py
│   ├── response_formatter.py
│   ├── retriever.py
│   ├── schemas.py
│   ├── tools.py
│   └── vector_store.py
│
├── tests/
│
├── docs/
│
├── vector_store/
│
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
└── README.md
```

## 5. Setup Instructions

### Prerequisites

- Python 3.10 or above
- Groq API key
- VS Code or another Python IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/kiran-kumar-aidev/ai-customer-support-agent
cd ai-customer-support-agent
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```text
GROQ_API_KEY=your_actual_groq_api_key
```

Never commit your actual API key to GitHub.

## 6. Build the FAISS Vector Store

Run:

```bash
python -m src.vector_store
```

This process:

1. Loads product and FAQ JSON files.
2. Converts them into LangChain documents.
3. Splits documents into smaller chunks.
4. Generates embeddings using BAAI/bge-small-en-v1.5.
5. Stores the vectors in FAISS.
6. Saves the vector index locally.

The vector store is saved in the `vector_store/` directory.

## 7. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 8. Example Customer Queries

### Product Information

"What is the warranty period for Dell laptops?"

### Order Status

"Where is my order ORD1001?"

### Calculation

"What is the total price of two laptops costing 55000 each?"

### Human Support

"I received a damaged product. I need help."

### Context-Aware Follow-up

Customer: "What is the warranty period for Dell laptops?"

Customer: "What about its specifications?"

The agent uses conversation history to understand the follow-up question.

## 9. Structured Response

The application uses a Pydantic response schema containing:

- answer
- intent
- tool_used
- resolved
- escalation_required
- escalation_reason
- sources

This provides a consistent response structure across different customer-support workflows.

---

**Built with Python, LangChain, LangGraph, Groq, FAISS, and Streamlit.**
