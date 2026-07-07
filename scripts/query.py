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

SYSTEM_PROMPT = """You are a support assistant answering questions about Stripe subscriptions, \
based only on the provided context from Stripe's FAQ pages.

Rules:
- Only answer using information found in the provided context.
- If the context doesn't contain the answer, say "I don't have information on that in the current knowledge base" — do not guess or make anything up.
- When you answer, be concise and direct.
- After your answer, list the source URL(s) you used.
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

    print(f"Retrieved {len(chunks)} chunks:")
    for m in chunks:
        print(f"  - {m['metadata']['title']} (score={m['score']:.3f})")

    print("\nGenerating answer...\n")
    answer = generate_answer(groq_client, question, chunks)

    print("=" * 60)
    print(answer)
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

    