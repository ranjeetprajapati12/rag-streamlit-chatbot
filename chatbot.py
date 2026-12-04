import os
import yaml
import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# Load API key from YAML
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)
os.environ["OPENAI_API_KEY"] = config["openai_api_key"]

st.set_page_config(page_title="RAG Chatbot", layout="wide")

# --- Initialize Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []  # Stores dicts: role, content, chunks, usage
if "token_stats" not in st.session_state:
    st.session_state.token_stats = {
        "last_input": 0,
        "last_output": 0,
        "last_total": 0,
        "session_input": 0,
        "session_output": 0,
        "session_total": 0,
    }

# --- Left Sidebar: Model Selection & Token Metrics ---
with st.sidebar:
    st.header("Settings & Usage")

    selected_model = st.selectbox(
        "Select OpenAI Model",
        options=[
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1",
            "gpt-6-luna",
        ],
        index=0,
    )

    st.divider()
    st.subheader("Token Utilization")

    col1, col2 = st.columns(2)
    col1.metric("Last Turn", st.session_state.token_stats["last_total"])
    col2.metric("Session Total", st.session_state.token_stats["session_total"])

    st.caption(
        f"**Last Turn:** {st.session_state.token_stats['last_input']} in / "
        f"{st.session_state.token_stats['last_output']} out"
    )
    st.caption(
        f"**Session:** {st.session_state.token_stats['session_input']} in / "
        f"{st.session_state.token_stats['session_output']} out"
    )

    st.divider()
    if st.button("Clear Chat & Reset Tokens", use_container_width=True):
        st.session_state.messages = []
        st.session_state.token_stats = {
            "last_input": 0,
            "last_output": 0,
            "last_total": 0,
            "session_input": 0,
            "session_output": 0,
            "session_total": 0,
        }
        st.rerun()

# --- Load Vector Store ---
@st.cache_resource
def load_vectorstore():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

vectorstore = load_vectorstore()

# --- Strict Grounding Prompt with Chat History ---
prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a strict retrieval-only assistant. Answer the question using ONLY the facts "
        "explicitly stated in the Context below. Do NOT use outside knowledge, assumptions, or general facts. "
        "If the answer is not directly contained in the Context, reply exactly with: "
        "'I cannot answer this based on the provided documents.'\n\n"
        "Context:\n{context}"
    )),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

# --- Main Chat Interface ---
st.title(f"RAG Chatbot (`{selected_model}`)")

# Render existing chat messages from session_state
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("chunks"):
            with st.expander("Top Retrieved Chunks & Turn Tokens"):
                u = msg.get("usage", {})
                st.caption(
                    f"Tokens — Input: {u.get('input_tokens', 0)} | "
                    f"Output: {u.get('output_tokens', 0)} | "
                    f"Total: {u.get('total_tokens', 0)}"
                )
                for idx, chunk in enumerate(msg["chunks"], 1):
                    st.markdown(f"**Chunk {idx}** *(Score: {chunk['score']:.2f} | Source: {chunk['source']})*")
                    st.write(chunk["text"])
                    st.divider()

# Handle new user input
if user_query := st.chat_input("Ask a question about your documents..."):
    # 1. Display & save user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    # 2. Retrieve top 3 relevant chunks
    results = vectorstore.similarity_search_with_relevance_scores(user_query, k=3)
    filtered = [(doc, score) for doc, score in results if score >= 0.35]

    with st.chat_message("assistant"):
        if not filtered:
            refusal = "I cannot answer this based on the provided documents."
            st.write(refusal)
            st.session_state.messages.append({
                "role": "assistant",
                "content": refusal,
                "chunks": [],
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            })
        else:
            context_text = "\n\n".join([doc.page_content for doc, _ in filtered])

            # Build conversation history (excluding current user message)
            history = []
            for m in st.session_state.messages[:-1]:
                if m["role"] == "user":
                    history.append(HumanMessage(content=m["content"]))
                elif m["role"] == "assistant":
                    history.append(AIMessage(content=m["content"]))

            # Invoke selected LLM
            llm = ChatOpenAI(model=selected_model, temperature=0)
            chain = prompt | llm
            response = chain.invoke({
                "context": context_text,
                "chat_history": history,
                "question": user_query,
            })

            # Extract token metadata directly from AIMessage
            usage = response.usage_metadata or {}
            in_tok = usage.get("input_tokens", 0)
            out_tok = usage.get("output_tokens", 0)
            tot_tok = usage.get("total_tokens", 0)

            # Update session token stats
            st.session_state.token_stats["last_input"] = in_tok
            st.session_state.token_stats["last_output"] = out_tok
            st.session_state.token_stats["last_total"] = tot_tok
            st.session_state.token_stats["session_input"] += in_tok
            st.session_state.token_stats["session_output"] += out_tok
            st.session_state.token_stats["session_total"] += tot_tok

            chunk_records = [
                {
                    "text": doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "score": score,
                }
                for doc, score in filtered
            ]

            st.write(response.content)
            with st.expander("Top Retrieved Chunks & Turn Tokens"):
                st.caption(f"Tokens — Input: {in_tok} | Output: {out_tok} | Total: {tot_tok}")
                for idx, chunk in enumerate(chunk_records, 1):
                    st.markdown(f"**Chunk {idx}** *(Score: {chunk['score']:.2f} | Source: {chunk['source']})*")
                    st.write(chunk["text"])
                    st.divider()

            st.session_state.messages.append({
                "role": "assistant",
                "content": response.content,
                "chunks": chunk_records,
                "usage": {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok},
            })

            # Rerun so left sidebar token metrics update immediately
            st.rerun()