"""Day 18: create a searchable product and store-policy knowledge base."""

import csv
import hashlib
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]


def main():
    # 1. Read a small sample from the product catalog.
    catalog = ROOT / "data" / "Fashion_Product_Images_Small" / "styles.csv"
    documents = []
    with catalog.open(encoding="utf-8-sig", newline="") as file:
        for product in csv.DictReader(file):
            description = (
                f"Product: {product['productDisplayName']}. "
                f"Type: {product['articleType']}. Color: {product['baseColour']}. "
                f"Category: {product['masterCategory']}. "
                f"For: {product['gender']}. Usage: {product['usage']}."
            )
            documents.append((description, f"product:{product['id']}", "product"))
            if len(documents) == 200:
                break

    # Read the store policy if available; otherwise use a clearly labeled example.
    policy = ROOT / "data" / "Store_Policy" / "product_policy.txt"
    if not policy.is_file():
        policy = ROOT / "data" / "Store_Policy" / "day18_example_policy.txt"
        print("Using example policy. Add data/Store_Policy/product_policy.txt for your store.")
    documents.append((policy.read_text(encoding="utf-8"), policy.name, "policy"))

    # 2. Split documents into small overlapping passages.
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
    chunks = []
    metadata = []
    for text, source, kind in documents:
        for number, chunk in enumerate(splitter.split_text(text)):
            chunks.append(chunk)
            metadata.append({"source": source, "type": kind, "chunk": number})

    # 3. Turn the passages into vectors and save them in ChromaDB.
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode(chunks, normalize_embeddings=True, show_progress_bar=True)
    database = chromadb.PersistentClient(path=str(ROOT / "models" / "day18_chroma"))
    # A collection name based on the content prevents old chunks mixing with new data.
    fingerprint = hashlib.sha256("\n".join(chunks).encode("utf-8")).hexdigest()[:12]
    collection = database.get_or_create_collection(
        name=f"retailmind_{fingerprint}", metadata={"hnsw:space": "cosine"}
    )
    collection.upsert(
        ids=[str(i) for i in range(len(chunks))],
        documents=chunks,
        metadatas=metadata,
        embeddings=vectors.tolist(),
    )
    print(f"Saved {collection.count()} passages in models/day18_chroma (collection: {collection.name})")

    # 4. Search the saved passages with example questions.
    for question in ["navy blue casual shirt", "What is the return policy?"]:
        query = model.encode([question], normalize_embeddings=True).tolist()
        results = collection.query(query_embeddings=query, n_results=min(3, len(chunks)))
        print(f"\nSearch: {question}")
        for text, info in zip(results["documents"][0], results["metadatas"][0]):
            print(f"- {info['source']}: {text}")


if __name__ == "__main__":
    main()
