import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]

HELP_CENTER_PATH = ROOT_DIR / "data" / "help_center.json"
INDEX_PATH = ROOT_DIR / "outputs" / "chroma_support_index"

COLLECTION_NAME = "zomato_support_policies"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    with HELP_CENTER_PATH.open("r", encoding="utf-8") as file:
        documents = json.load(file)

    if not documents:
        raise ValueError("Help center contains no documents.")

    ids = []
    texts = []
    metadata = []

    for document in documents:
        doc_id = document["doc_id"]
        text = document["text"]

        ids.append(doc_id)
        texts.append(f"{doc_id}: {text}")
        metadata.append({"doc_id": doc_id})

    return ids, texts, metadata


def build_index():
    print("Loading help-center documents...")

    ids, texts, metadata = load_documents()
    print(f"Loaded {len(texts)} documents.")

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Generating normalized embeddings...")

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    INDEX_PATH.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(INDEX_PATH))

    existing = [collection.name for collection in client.list_collections()]

    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadata,
    )

    print("\nIndex created successfully.")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Documents indexed: {collection.count()}")
    print(f"Persistent location: {INDEX_PATH}")


if __name__ == "__main__":
    build_index()
