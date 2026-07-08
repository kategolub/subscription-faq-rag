import os
import sys
from dotenv import load_dotenv
from pinecone import Pinecone
from groq import Groq

load_dotenv()

INDEX_NAME = "subscription-faqs"
EMBEDDING_MODEL = "llama-text-embed-v2"
GENERATION_MODEL = "llama-3.3-70b-versatile"
TOP_K = 4
SIMILARITY_THRESHOLD = 0.35  # based on testing: relevant questions ~0.45-0.65, irrelevant <0.05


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


def build_prompt(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for match in chunks:
        meta = match["metadata"]
        context_blocks.append(
            f"[Source: {meta['title']} ({meta['url']})]\n{meta['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    return f"""Context:
{context}

Question: {question}

Answer the question using only the context above."""


def generate_answer(groq_client: Groq, question: str, chunks: list[dict]) -> str:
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

    print("Retrieving relevant chunks...")
    chunks = retrieve_chunks(index, query_vector, TOP_K)

    top_score = chunks[0]["score"] if chunks else 0
    print(f"Retrieved {len(chunks)} chunks (top score={top_score:.3f}):")
    for m in chunks:
        print(f"  - {m['metadata']['title']} (score={m['score']:.3f})")

    if top_score < SIMILARITY_THRESHOLD:
        print("\n" + "=" * 60)
        print("I don't have information on that in the current knowledge base.")
        print("(No sufficiently relevant content found — skipped LLM generation.)")
        print("=" * 60)
        return

    print("\nGenerating answer...\n")
    answer = generate_answer(groq_client, question, chunks)

    # Build sources ourselves from metadata, not from the LLM's output
    seen_urls = set()
    sources = []
    for m in chunks:
        url = m["metadata"]["url"]
        if url not in seen_urls:
            seen_urls.add(url)
            sources.append(f"{m['metadata']['title']}: {url}")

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

