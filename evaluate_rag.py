import os
import yaml
import pandas as pd
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from ragas import evaluate
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# 1. Load OpenAI API key from config.yaml
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)
os.environ["OPENAI_API_KEY"] = config["openai_api_key"]

# 2. Connect to your existing ChromaDB vector store & RAG chain
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a strict retrieval-only assistant. Answer the question using ONLY the facts "
        "explicitly stated in the Context below. Do NOT use outside knowledge, assumptions, or general facts. "
        "If the answer is not directly contained in the Context, reply exactly with: "
        "'I cannot answer this based on the provided documents.'\n\n"
        "Context:\n{context}"
    )),
    ("human", "{question}")
])
chain = prompt | llm

# 3. Define your evaluation test set (Replace with questions & ground-truth answers from your ./data files)
test_cases = [
    {
        "question": "waht is RAG?",
        "ground_truth": "Retrieval-Augmented Generation (RAG) is an AI technique that pulls relevant info from external sources—like documents, databases, or live data—before a large language model (LLM) writes an answer."
    },
    {
        "question": "What is Agentic AI?",
        "ground_truth": "Agentic AI is an approach to artificial intelligence where systems pursue goals, make decisions, and take actions with minimal human supervision"
    },
]

# 4. Run each test question through your RAG pipeline (Top 3 chunks, score >= 0.35)
records = []
for item in test_cases:
    q = item["question"]
    results = vectorstore.similarity_search_with_relevance_scores(q, k=3)
    filtered_docs = [doc for doc, score in results if score >= 0.35]

    retrieved_contexts = [doc.page_content for doc in filtered_docs]

    if not retrieved_contexts:
        generated_answer = "I cannot answer this based on the provided documents."
    else:
        context_text = "\n\n".join(retrieved_contexts)
        response = chain.invoke({"context": context_text, "question": q})
        generated_answer = response.content

    records.append({
        "user_input": q,
        "retrieved_contexts": retrieved_contexts,
        "response": generated_answer,
        "reference": item["ground_truth"],
    })

eval_dataset = Dataset.from_list(records)

# 5. Wrap LangChain LLM & Embeddings for RAGAS evaluation
evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
evaluator_embeddings = LangchainEmbeddingsWrapper(embeddings)

metrics = [
    Faithfulness(llm=evaluator_llm),
    AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    ContextPrecision(llm=evaluator_llm),
    ContextRecall(llm=evaluator_llm),
]

# 6. Execute RAGAS evaluation and save detailed report
print("Running RAGAS evaluation...")
result = evaluate(
    dataset=eval_dataset,
    metrics=metrics,
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
)

print("\n=== Aggregate RAGAS Scores ===")
print(result)

df = result.to_pandas()
df.to_csv("ragas_evaluation_report.csv", index=False)
print("\nDetailed per-question scores saved to ragas_evaluation_report.csv")