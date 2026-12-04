import os
import yaml
import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.callbacks import UsageMetadataCallbackHandler

# Load API key from YAML
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)
os.environ["OPENAI_API_KEY"] = config["openai_api_key"]

st.set_page_config(page_title="RAG Assistant", layout="wide")
st.title("RAG System (GPT-4o-mini + ChromaDB)")

@st.cache_resource
def load_resources():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # Top 3 chunks
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    return retriever, llm

retriever, llm = load_resources()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a strict retrieval-only assistant. Answer the question using ONLY the facts "
        "explicitly stated in the Context below. Do NOT use outside knowledge, assumptions, or general facts. "
        "If the answer is not directly contained in the Context, reply exactly with: "
        "'I cannot answer this based on the provided documents.'\n\n"
        "Context:\n{context}"),
    ("human", "{question}")
])

query = st.text_input("Ask a question about your documents:")

if query:
    # 1. Retrieve top 3 chunks
    docs = retriever.invoke(query)
    context_text = "\n\n".join([doc.page_content for doc in docs])

    # 2. Generate response & capture token usage
    cb = UsageMetadataCallbackHandler()
    chain = prompt | llm
    response = chain.invoke({"context": context_text, "question": query}, config={"callbacks": [cb]})

    # 3. Display Answer
    st.subheader("Answer")
    st.write(response.content)

    # 4. Display Token Utilization
    st.subheader("Token Utilization")
    usage = cb.usage_metadata.get("gpt-4o-mini", {})
    st.json({
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0)
    })

    # 5. Display Top 3 Retrieved Chunks
    st.subheader("Top 3 Retrieved Chunks")
    for i, doc in enumerate(docs, 1):
        with st.expander(f"Chunk {i} — Source: {doc.metadata.get('source', 'Unknown')}"):
            st.write(doc.page_content)