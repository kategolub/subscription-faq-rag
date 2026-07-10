import os
import sys
from typing import Any
from dotenv import load_dotenv
from pinecone import Pinecone
from groq import Groq
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from chunking import load_chunks

load_dotenv()

INDEX_NAME = "subscription-faqs"
EMBEDDING_MODEL = "llama-text-embed-v2"
GENERATION_MODEL = "llama-3.3-70b-versatile"
TOP_K = 4
SIMILARITY_THRESHOLD = 0.35  # based on testing: relevant questions ~0.45-0.65, irrelevant <0.05
HYBRID_WEIGHTS = [0.7, 0.3]  # [dense, bm25] — dense weighted higher: BM25 IDF is noisier on this
# corpus since nearly every doc contains "subscription", so BM25 has less to discriminate on


SYSTEM_PROMPT = """You are a support assistant answering questions about Stripe subscriptions, \
based only on the provided context from Stripe's FAQ pages.

Rules:
- Only answer using information found in the provided context.
- If the context doesn't contain the answer, say "I don't have information on that in the current knowledge base" — do not guess or make anything up.
- Be concise and direct.
- Do not include URLs or source citations in your answer — sources will be listed separately.
- If the retrieved context only addresses a narrow or specific scenario rather than the general question asked, say so explicitly (e.g., "I don't have a general refund policy in my knowledge base, but I do have information about refunds in one specific case: ...") instead of presenting the narrow case as if it were the complete answer.
"""


def embed_query(pc: Pinecone, query: str) -> list[float]:
    result = pc.inference.embed(
        model=EMBEDDING_MODEL,
        inputs=[query],
        parameters={"input_type": "query", "truncate": "END"},
    )
    return result[0]["values"]


def retrieve_chunks(index, query_vector: list[float], top_k: int) -> list[dict]:
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
    )
    return results["matches"]


class PineconeDenseRetriever(BaseRetriever):
    """Wraps the existing dense Pinecone search as a LangChain retriever, so it can be
    combined with BM25Retriever inside EnsembleRetriever."""

    pc: Any
    index: Any
    top_k: int = TOP_K

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        query_vector = embed_query(self.pc, query)
        matches = retrieve_chunks(self.index, query_vector, self.top_k)
        return [
            Document(page_content=m["metadata"]["text"], metadata=m["metadata"])
            for m in matches
        ]


def build_bm25_retriever(top_k: int = TOP_K) -> BM25Retriever:
    """Builds an in-memory BM25 index from the same chunks/metadata used to populate
    Pinecone (via chunking.load_chunks), so both retrievers rank identical text units."""
    _, texts, metadatas = load_chunks()
    retriever = BM25Retriever.from_texts(texts, metadatas=metadatas)
    retriever.k = top_k
    return retriever


def build_ensemble_retriever(pc: Pinecone, index, top_k: int = TOP_K) -> EnsembleRetriever:
    """Dense (Pinecone) + sparse (BM25) retrieval, fused with Reciprocal Rank Fusion."""
    dense_retriever = PineconeDenseRetriever(pc=pc, index=index, top_k=top_k)
    bm25_retriever = build_bm25_retriever(top_k=top_k)
    return EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=HYBRID_WEIGHTS,
        # Rank/dedupe by source URL, not exact chunk text: otherwise a doc split across
        # multiple chunks splits its rank evidence across separate RRF entries too, letting
        # a single-chunk doc found by both retrievers outrank it even at a worse rank.
        id_key="url",
        # RRF's default c=60 is tuned for large (web-scale) candidate lists, where rank
        # differences of dozens matter little. With only top_k=4 candidates per retriever,
        # 1/(60+rank) barely varies across ranks 0-3 — so a mediocre match found by BOTH
        # retrievers can outrank a rank-0 match found by only one. c=1 makes rank position
        # dominate again, appropriate for this small a candidate pool.
        c=1,
    )


def build_prompt(question: str, chunks: list[Document]) -> str:
    context_blocks = []
    for doc in chunks:
        meta = doc.metadata
        context_blocks.append(
            f"[Source: {meta['title']} ({meta['url']})]\n{doc.page_content}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    return f"""Context:
{context}

Question: {question}

Answer the question using only the context above."""


def generate_answer(groq_client: Groq, question: str, chunks: list[Document]) -> str:
    user_prompt = build_prompt(question, chunks)

    response = groq_client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


def ask(question: str):
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
    index = pc.Index(INDEX_NAME)

    print(f"\nQuestion: {question}")
    print("Embedding query...")
    query_vector = embed_query(pc, question)

    print("Checking relevance (dense similarity)...")
    dense_matches = retrieve_chunks(index, query_vector, TOP_K)

    top_score = dense_matches[0]["score"] if dense_matches else 0
    print(f"Top dense score={top_score:.3f}")

    if top_score < SIMILARITY_THRESHOLD:
        print("\n" + "=" * 60)
        print("I don't have information on that in the current knowledge base.")
        print("(No sufficiently relevant content found — skipped LLM generation.)")
        print("=" * 60)
        return

    print("Retrieving relevant chunks (hybrid: dense + BM25, RRF fusion)...")
    ensemble_retriever = build_ensemble_retriever(pc, index)
    # EnsembleRetriever returns the union of each retriever's own top_k (up to 2*TOP_K
    # once deduped) — cap back to TOP_K post-fusion so prompt size doesn't silently grow.
    chunks = ensemble_retriever.invoke(question)[:TOP_K]
    for doc in chunks:
        print(f"  - {doc.metadata['title']}")

    print("\nGenerating answer...\n")
    answer = generate_answer(groq_client, question, chunks)

    # Build sources ourselves from metadata, not from the LLM's output
    seen_urls = set()
    sources = []
    for doc in chunks:
        url = doc.metadata["url"]
        if url not in seen_urls:
            seen_urls.add(url)
            sources.append(f"{doc.metadata['title']}: {url}")

    print("=" * 60)
    print(answer)
    print("\nSources:")
    for s in sources:
        print(f"  - {s}")
    print("=" * 60)


def main():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        ask(question)
    else:
        print("Enter your question (Ctrl+C to exit):")
        while True:
            question = input("\n> ")
            if question.strip():
                ask(question)


if __name__ == "__main__":
    main()

