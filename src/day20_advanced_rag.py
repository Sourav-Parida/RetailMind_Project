"""Day 20: hybrid retrieval + cross-encoder reranking. Run: python src/day20_advanced_rag.py"""
import json
import os
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

from d18_preprocess import BASE_DIR, COLLECTION_NAME, EMBEDDING_MODEL, VECTORSTORE_DIR

DB_PATH = VECTORSTORE_DIR
QA_PATH = BASE_DIR / "data" / "Store_Policy" / "day20_evaluation.json"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
load_dotenv(BASE_DIR / ".env")
LLM_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

PROMPT = ChatPromptTemplate.from_messages([
("system", """You are RetailMind, an assistant for retail staff.
Use retrieved passages as evidence. Combine relevant passages when useful.
For product searches, give close matches and state which requested attributes
are not available. For policy questions, never invent missing rules or timelines.
Give supported partial answers and clearly identify missing details.
Cite passages as [Source 1], [Source 2]. Be concise."""),
("human", "Retrieved context:\\n{context}\\n\\nQuestion: {question}\\nAnswer with source citations.")
])

def connect_store():
    if not (DB_PATH / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"Day 18 vector store not found: {DB_PATH}")
    emb = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
        model_kwargs={"device":"cpu"}, encode_kwargs={"normalize_embeddings":True})
    return Chroma(collection_name=COLLECTION_NAME, persist_directory=str(DB_PATH), embedding_function=emb)

def load_corpus(store):
    data = store.get(include=["documents", "metadatas"])
    docs = [Document(page_content=t, metadata=m or {}) for t,m in zip(data["documents"], data["metadatas"]) if t]
    if not docs: raise ValueError("No documents in Chroma collection. Check collection name.")
    return docs

def merge_unique(*groups):
    seen, out = set(), []
    for group in groups:
        for d in group:
            key = d.page_content
            if key not in seen: seen.add(key); out.append(d)
    return out

def hybrid_retrieve(question, store, corpus, bm25, k=8):
    vector_docs = store.similarity_search(question, k=k)
    keyword_docs = bm25.get_top_n(question.lower().split(), corpus, n=k)
    return merge_unique(vector_docs, keyword_docs)

def rerank(question, docs, cross_encoder, k=4):
    if not docs: return []
    scores = cross_encoder.predict([[question, d.page_content] for d in docs])
    return [d for _,d in sorted(zip(scores,docs), key=lambda x: float(x[0]), reverse=True)[:k]]

def make_context(docs):
    blocks=[]
    for i,d in enumerate(docs,1):
        meta=d.metadata or {}
        source=meta.get("source_file") or meta.get("source") or meta.get("source_type") or "Knowledge base"
        blocks.append(f"[Source {i}] {source}\\n{d.page_content}")
    return "\\n\\n".join(blocks) if blocks else "No relevant passages retrieved."

def main():
    questions = json.loads(QA_PATH.read_text(encoding="utf-8-sig"))
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Set GEMINI_API_KEY in the repository-root .env file.")
    store=connect_store()
    corpus=load_corpus(store)
    bm25=BM25Okapi([d.page_content.lower().split() for d in corpus])
    cross=CrossEncoder(RERANK_MODEL)
    llm=ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0, api_key=api_key)
    chain=PROMPT | llm | StrOutputParser()
    print(f"Loaded {len(corpus)} chunks and {len(questions)} evaluation questions.")
    for item in questions:
        question = item["question"]
        print(f"\nQuestion: {question}")
        docs = rerank(question, hybrid_retrieve(question, store, corpus, bm25), cross)
        answer = chain.invoke({"question": question, "context": make_context(docs)})
        print("\nAnswer:\n", answer)
        print("\nReference answer:\n", item["ground_truth"])
        print("\nSupporting passages:")
        for i, doc in enumerate(docs, 1):
            print(f"\n[Source {i}] {doc.metadata}\n{doc.page_content}")


if __name__ == "__main__":
    main()
