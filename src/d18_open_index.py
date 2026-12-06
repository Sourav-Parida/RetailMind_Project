"""Shared Day 18 helper: open index."""

import os

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def open_index(project_root):
    import chromadb
    from sentence_transformers import SentenceTransformer
    folder = project_root / "models" / "day18_chroma"
    if not (folder / "chroma.sqlite3").is_file():
        raise FileNotFoundError("Run Day 18 first to build the knowledge base.")
    db = chromadb.PersistentClient(path=str(folder))
    names = [getattr(x, "name", x) for x in db.list_collections()]
    names = [x for x in names if x.startswith("retailmind_")]
    name = os.getenv("DAY18_COLLECTION") or (names[0] if len(names) == 1 else None)
    if name not in names:
        raise ValueError(f"Set DAY18_COLLECTION to one of: {names}")
    collection = db.get_collection(name)
    if not collection.count():
        raise ValueError("Day 18 collection is empty.")
    return collection, SentenceTransformer(EMBEDDING_MODEL)
