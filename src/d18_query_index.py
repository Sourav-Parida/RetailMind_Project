"""Shared Day 18 helper: query index."""

def query_index(collection, embedder, question, limit=3):
    """Return the nearest passages and their identifiers from the Day 18 index."""
    vector = embedder.encode([question], normalize_embeddings=True).tolist()

    return collection.query(
        query_embeddings=vector,
        n_results=min(limit, collection.count()),
        include=["documents", "metadatas"],
    )
