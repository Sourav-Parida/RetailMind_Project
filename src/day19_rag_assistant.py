"""Day 19 RetailMind RAG assistant. Run: python src/day19_rag_assistant.py"""
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from d18_preprocess import BASE_DIR, COLLECTION_NAME, EMBEDDING_MODEL, VECTORSTORE_DIR

DB_PATH = VECTORSTORE_DIR
load_dotenv(BASE_DIR / ".env")
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def load_vector_store():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Day 18 vector store not found: {DB_PATH}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(DB_PATH),
        embedding_function=embeddings,
    )

PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are RetailMind, an assistant for retail staff.
Use ONLY the retrieved context to answer.
If the answer is not in the context, say:
"I couldn't find enough information in the knowledge base to answer that."
Never guess or invent policies. Cite source labels such as [Source 1].
Keep answers clear and concise."""),
    ("human", """Retrieved context:
{context}

Question: {question}

Answer using only the context and cite the source labels."""),
])

def create_rag_chain():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Add GEMINI_API_KEY to the repository-root .env file.")
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0, api_key=api_key)
    return PROMPT | llm | StrOutputParser()

def format_documents(documents):
    parts = []
    for i, doc in enumerate(documents, start=1):
        meta = doc.metadata or {}
        source = meta.get("source_file") or meta.get("source") or "Unknown source"
        kind = meta.get("source_type", "unknown")
        product_id = meta.get("product_id")
        label = f"[Source {i}] File: {source} | Type: {kind}"
        if product_id is not None:
            label += f" | Product ID: {product_id}"
        parts.append(f"{label}\nPassage: {doc.page_content}")
    return "\n\n".join(parts) if parts else "No relevant documents were retrieved."

def answer_question(question, vector_store=None, rag_chain=None, top_k=4):
    vector_store = vector_store or load_vector_store()
    rag_chain = rag_chain or create_rag_chain()
    docs = vector_store.similarity_search(question, k=top_k)
    answer = rag_chain.invoke({
        "question": question,
        "context": format_documents(docs),
    })
    sources = []
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        sources.append({
            "source_label": f"Source {i}",
            "source_file": meta.get("source_file") or meta.get("source") or "Unknown source",
            "source_type": meta.get("source_type", "unknown"),
            "product_id": meta.get("product_id"),
            "passage": doc.page_content,
        })
    return {"question": question, "answer": answer, "sources": sources}

def print_result(result):
    print("\nQUESTION\n", result["question"])
    print("\nANSWER\n", result["answer"])
    print("\nSUPPORTING PASSAGES")
    if not result["sources"]:
        print("No supporting passages retrieved.")
    for item in result["sources"]:
        print(f"\n[{item['source_label']}] {item['source_file']} ({item['source_type']})")
        if item["product_id"] is not None:
            print("Product ID:", item["product_id"])
        print(item["passage"])

if __name__ == "__main__":
    store = load_vector_store()
    chain = create_rag_chain()
    print("RetailMind Day 19 RAG Assistant — type exit to stop.")
    while True:
        question = input("\nAsk a retail question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            try:
                print_result(answer_question(question, store, chain))
            except Exception as exc:
                print("Unable to answer:", exc)
