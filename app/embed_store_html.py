import os
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

_APP_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _APP_DIR.parent

if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

VECTORSTORE_PATH = str(_ROOT_DIR / "vectorstore")
COLLECTION_NAME = "apple_financial_reports"

print("Building chunks (runs chunk_html pipeline)...")

import chunk_html  # noqa: E402

chunks = chunk_html.chunks

print(f"Loaded {len(chunks)} chunks to embed.")

print("Loading embedding model...")

model = SentenceTransformer("BAAI/bge-large-en-v1.5")

print("Embedding model loaded.")

client = chromadb.PersistentClient(
    path=VECTORSTORE_PATH,
    settings=Settings(anonymized_telemetry=False),
)

try:
    client.delete_collection(COLLECTION_NAME)
    print(f"Deleted existing collection '{COLLECTION_NAME}'.")
except ValueError:
    pass

collection = client.create_collection(name=COLLECTION_NAME)

print("Storing embeddings...")

BATCH_SIZE = 32
all_metadatas = []

for i in range(0, len(chunks), BATCH_SIZE):

    batch = chunks[i:i + BATCH_SIZE]

    texts = [chunk["text"] for chunk in batch]
    metadatas = [chunk["metadata"] for chunk in batch]
    all_metadatas.extend(metadatas)

    ids = []

    for idx, chunk in enumerate(batch):
        metadata = chunk["metadata"]
        year = metadata.get("year", "unknown")
        section = metadata.get("section", "general")
        chunk_id = metadata.get("chunk_id", idx)

        ids.append(f"{year}_{section}_{chunk_id}")

    embeddings = model.encode(texts, show_progress_bar=False).tolist()

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    print(f"Stored batch {i // BATCH_SIZE + 1}")

print("\nAll embeddings stored successfully.")

from collections import Counter

section_counts = Counter(m["section"] for m in all_metadatas)
print("Sections stored:", dict(section_counts))
