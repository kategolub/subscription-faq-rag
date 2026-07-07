import json
import os
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_FILE = Path("raw_docs/subscription_faqs.json")
INDEX_NAME = "subscription-faqs"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
EMBEDDING_MODEL = "llama-text-embed-v2"  # free on Pinecone's Starter tier


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def embed_texts(pc: Pinecone, texts: list[str], input_type: str) -> list[list[float]]:
    """Embed a list of texts using Pinecone's hosted inference API, batching to stay under limits."""
    all_embeddings = []
    batch_size = 96  # Pinecone per-request batch limit
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        result = pc.inference.embed(
            model=EMBEDDING_MODEL,
            inputs=batch,
            parameters={"input_type": input_type, "truncate": "END"},
        )
        all_embeddings.extend([item["values"] for item in result])
        print(f"  Embedded {start + len(batch)}/{len(texts)}")
    return all_embeddings


def main():
    docs = json.loads(INPUT_FILE.read_text())
    print(f"{len(docs)} source documents loaded")

    ids, texts, metadatas = [], [], []
    for doc in docs:
        chunks = chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc['url'].split('/')[-1]}-chunk{i}"
            ids.append(chunk_id)
            texts.append(chunk)
            metadatas.append({
                "url": doc["url"],
                "title": doc["title"],
                "chunk_index": i,
                "text": chunk,
            })

    print(f"{len(ids)} chunks created")

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    print(f"Creating embeddings with '{EMBEDDING_MODEL}'...")
    embeddings = embed_texts(pc, texts, input_type="query")
    dim = len(embeddings[0])
    print(f"Embeddings created, dimension={dim}")

    if not pc.has_index(INDEX_NAME):
        print(f"Creating index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    index = pc.Index(INDEX_NAME)

    vectors = [
        {"id": ids[i], "values": embeddings[i], "metadata": metadatas[i]}
        for i in range(len(ids))
    ]

    batch_size = 100
    for start in range(0, len(vectors), batch_size):
        batch = vectors[start:start + batch_size]
        index.upsert(vectors=batch)
        print(f"Upserted batch {start}-{start + len(batch)}")

    print(f"\nDone. {len(vectors)} chunks upserted into Pinecone index '{INDEX_NAME}'")


if __name__ == "__main__":
    main()
