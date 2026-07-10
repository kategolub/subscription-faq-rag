import json
from pathlib import Path

INPUT_FILE = Path("raw_docs/subscription_faqs.json")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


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


def load_chunks(input_file: Path = INPUT_FILE) -> tuple[list[str], list[str], list[dict]]:
    """Load source docs and split into chunks, returning parallel (ids, texts, metadatas).

    Shared by build_index.py (Pinecone upsert) and query.py (BM25 retriever) so both
    retrieval paths see identical chunks/IDs/metadata.
    """
    docs = json.loads(input_file.read_text())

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

    return ids, texts, metadatas
