"""Shared Day 20 helper: make retriever."""

from functools import partial

from .d18_query_index import query_index


def make_retriever(collection, embedder, candidate_count=10, top_k=3, rerank=True):
    from langchain_community.retrievers import BM25Retriever
    from langchain_core.documents import Document
    from sentence_transformers import CrossEncoder
    if candidate_count < 1 or top_k < 1:
        raise ValueError("candidate_count and top_k must be positive")
    rows = collection.get(include=["documents", "metadatas"])
    docs = [Document(page_content=text, metadata={**(meta or {}), "id": ident})
            for ident, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"])]
    keyword = BM25Retriever.from_documents(docs, k=min(candidate_count, len(docs)))
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2") if rerank else None
    return partial(
        retrieve_hybrid,
        collection=collection,
        embedder=embedder,
        keyword=keyword,
        cross_encoder=cross_encoder,
        candidate_count=candidate_count,
        top_k=top_k,
    )


def retrieve_hybrid(
    question, *, collection, embedder, keyword, cross_encoder, candidate_count, top_k
):
    """Combine vector and keyword rankings, rerank, and return the top passages."""
    from langchain_core.documents import Document

    result = query_index(collection, embedder, question, candidate_count)
    vector_docs = [Document(page_content=t, metadata={**(m or {}), "id": i})
                for i, t, m in zip(result["ids"][0], result["documents"][0], result["metadatas"][0])]
    # Reciprocal rank fusion is independent of incompatible BM25/vector score scales.
    scores, merged = {}, {}
    for ranking in (vector_docs, keyword.invoke(question)):
        for rank, doc in enumerate(ranking, 1):
            ident = doc.metadata["id"]
            merged[ident] = doc
            scores[ident] = scores.get(ident, 0) + 1 / (60 + rank)
    candidates = sorted(merged.values(), key=lambda d: scores[d.metadata["id"]], reverse=True)
    if cross_encoder and candidates:
        relevance = cross_encoder.predict([(question, d.page_content) for d in candidates])
        candidates = [d for _, d in sorted(zip(relevance, candidates), key=lambda pair: pair[0], reverse=True)]
    return [{"text": d.page_content, "source": d.metadata.get("source", "unknown"),
            "chunk": d.metadata.get("chunk", 0)} for d in candidates[:top_k]]
