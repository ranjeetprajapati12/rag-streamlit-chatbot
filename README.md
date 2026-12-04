# Streamlit RAG System & Chatbot (`uv` + ChromaDB + OpenAI)
### Developed by Ranjeet Prajapati
A Retrieval-Augmented Generation (RAG) application and multi-turn chatbot built with **Streamlit**, **LangChain**, **ChromaDB**, and **OpenAI**, managed via **`uv`**.

## Features
- **Standalone Data Ingestion (`ingest.py`):** Loads `.txt` and `.pdf` documents from `./data`, splits them into chunks, and persists vector embeddings in `./chroma_db` using `text-embedding-3-small`.
- **Single-Query RAG Search (`app.py`):** Retrieves the top 3 relevant chunks (`score >= 0.35`), enforces strict context-only answering, and displays input/output token usage.
- **Session-Aware RAG Chatbot (`chatbot.py`):**
  - Persists conversation history and retrieved chunk citations in `st.session_state`.
  - Sidebar model selector (`gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1`, `gpt-6-luna`).
  - Live token tracker with a strict **400-token budget per chat session**.

## Project Structure
```text
rag_app/
├── pyproject.toml        # Project metadata & dependencies (uv)
├── uv.lock               # Locked dependency tree
├── config.example.yaml   # Template for OpenAI API key
├── ingest.py             # Document ingestion pipeline
├── app.py                # Single-turn RAG search UI
├── chatbot.py            # Multi-turn RAG chatbot UI
├── data/                 # Local source documents (ignored by Git)
└── chroma_db/            # Persisted ChromaDB vector store (ignored by Git)
