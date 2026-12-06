import json
import shutil
from pathlib import Path

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "Day18_Knowledge_Base"
POLICY_DIR = DATA_DIR
STYLES_CSV = DATA_DIR / "styles.csv"

VECTORSTORE_DIR = BASE_DIR / "models" / "day18_vectorstore"
METADATA_PATH = VECTORSTORE_DIR / "metadata.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "retailmind_knowledge_base"

ROWS_PER_DOCUMENT = 5
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


# 2. LOAD HUGGING FACE EMBEDDINGS


def get_embeddings():
    """
    Load the local Hugging Face embedding model.
    No external embedding API is required.
    """

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# 3. LOAD PRODUCT AND POLICY DOCUMENTS


def load_documents(rows_per_document=ROWS_PER_DOCUMENT):
    """
    Read a large styles.csv in batches.

    Multiple product records are grouped into one Document
    to reduce the number of embedding inputs.

    Policy files are loaded separately.
    """

    if not STYLES_CSV.exists():
        raise FileNotFoundError(f"styles.csv not found at: {STYLES_CSV}")

    documents = []

    for dataframe in pd.read_csv(
        STYLES_CSV,
        engine="python",
        on_bad_lines="warn",
        chunksize=rows_per_document * 10,
    ):
        for start in range(0, len(dataframe), rows_per_document):
            batch = dataframe.iloc[start : start + rows_per_document]

            product_texts = []
            product_ids = []

            for _, row in batch.iterrows():
                details = [
                    f"{key}: {value}"
                    for key, value in row.items()
                    if pd.notna(value) and str(value).strip()
                ]

                if details:
                    product_texts.append("Product: " + ". ".join(details))

                    product_id = row.get("id")

                    if pd.notna(product_id):
                        product_ids.append(str(product_id))

            if product_texts:
                documents.append(
                    Document(
                        page_content="\n\n".join(product_texts),
                        metadata={
                            "source": "product",
                            "file": "styles.csv",
                            "product_ids": ",".join(product_ids),
                            "product_count": len(product_texts),
                        },
                    )
                )

    # Load policy and FAQ documents.
    if POLICY_DIR.exists():
        policy_files = list(POLICY_DIR.glob("*.md")) + list(POLICY_DIR.glob("*.txt"))

        for path in sorted(policy_files):
            content = path.read_text(encoding="utf-8").strip()

            if content:
                documents.append(
                    Document(
                        page_content=content,
                        metadata={"source": "policy", "file": path.name},
                    )
                )

    print("Total loaded documents:", len(documents))

    return documents


# 4. SPLIT DOCUMENTS INTO CHUNKS


def split_documents(documents):
    """
    Split documents into smaller chunks
    for better semantic retrieval.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    return splitter.split_documents(documents)


# 5. BUILD PERSISTENT CHROMADB


def build_knowledge_base(batch_size=100, rebuild=False):
    """
    Build the RetailMind vector database.

    Documents are embedded locally using Hugging Face
    and stored persistently in ChromaDB.

    Set rebuild=True to replace the existing collection.
    """

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    # Delete old collection only when explicitly requested.
    if rebuild and VECTORSTORE_DIR.exists():
        shutil.rmtree(VECTORSTORE_DIR)

        VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    # Load documents.
    documents = load_documents()

    # Split documents.
    all_documents = split_documents(documents)

    if not all_documents:
        raise ValueError("No documents available for indexing.")

    product_chunks = [
        doc for doc in all_documents if doc.metadata.get("source") == "product"
    ]

    policy_chunks = [
        doc for doc in all_documents if doc.metadata.get("source") == "policy"
    ]

    print("\nIndexing summary")
    print("---------------------------")
    print("Product chunks:", len(product_chunks))
    print("Policy chunks:", len(policy_chunks))
    print("Total chunks:", len(all_documents))

    # Load local embeddings.
    embeddings = get_embeddings()

    # Connect to persistent ChromaDB.
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_DIR),
    )

    # Generate stable IDs so repeated builds update
    # existing records instead of duplicating them.
    all_ids = [f"chunk_{i}" for i in range(len(all_documents))]

    # Insert or update documents in batches.
    for start in range(0, len(all_documents), batch_size):
        batch = all_documents[start : start + batch_size]
        batch_ids = all_ids[start : start + batch_size]

        vector_store.add_documents(documents=batch, ids=batch_ids)

        print(
            f"Indexed {min(start + batch_size, len(all_documents))}"
            f"/{len(all_documents)} chunks"
        )

    # Remove stale chunks left from an earlier larger index.
    collection = vector_store._collection

    existing = collection.get(include=[])

    existing_ids = existing["ids"]

    current_ids = set(all_ids)

    stale_ids = [doc_id for doc_id in existing_ids if doc_id not in current_ids]

    if stale_ids:
        vector_store.delete(ids=stale_ids)

    # Save indexing metadata.
    store_metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "product_chunks": len(product_chunks),
        "policy_chunks": len(policy_chunks),
        "total_vectors": len(all_documents),
        "catalog_csv": str(STYLES_CSV),
    }

    METADATA_PATH.write_text(json.dumps(store_metadata, indent=2), encoding="utf-8")

    print("\nChromaDB saved successfully!")
    print("Location:", VECTORSTORE_DIR)

    print(json.dumps(store_metadata, indent=2))

    return vector_store


# 6. LOAD EXISTING CHROMADB


def load_vector_store():
    """
    Load the already-created persistent ChromaDB.
    Does not rebuild or re-embed documents.
    """

    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            "Vector database not found. " "Run build_knowledge_base() first."
        )

    embeddings = get_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_DIR),
    )


# 7. SEMANTIC SEARCH


def search_knowledge_base(query, top_k=5, source=None):
    """
    Search the RetailMind knowledge base.

    source can be:
        None      -> Search everything
        product   -> Search products only
        policy    -> Search policies only
    """

    vector_store = load_vector_store()

    search_filter = None

    if source in ["product", "policy"]:
        search_filter = {"source": source}

    results = vector_store.similarity_search(query=query, k=top_k, filter=search_filter)

    return results


# 8. SEARCH WITH RELEVANCE SCORES


def search_with_scores(query, top_k=5, source=None):
    """
    Return matching documents with Chroma relevance scores.
    Higher relevance scores are better.
    """

    vector_store = load_vector_store()

    search_filter = None

    if source in ["product", "policy"]:
        search_filter = {"source": source}

    results = vector_store.similarity_search_with_relevance_scores(
        query=query, k=top_k, filter=search_filter
    )

    return results


# 9. DATABASE INFORMATION


def get_database_info():
    """
    Display the number of vectors stored in ChromaDB.
    """

    vector_store = load_vector_store()

    collection = vector_store._collection

    count = collection.count()

    print("Collection:", COLLECTION_NAME)
    print("Embedding model:", EMBEDDING_MODEL)
    print("Total stored vectors:", count)

    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

        print("\nIndex metadata:")
        print(json.dumps(metadata, indent=2))

    return count
