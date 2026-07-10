import os
from dotenv import load_dotenv
from pinecone import Pinecone
from groq import Groq

from query import (
    embed_query,
    retrieve_chunks,
    generate_answer,
    build_ensemble_retriever,
    INDEX_NAME,
    TOP_K,
    SIMILARITY_THRESHOLD,
)

load_dotenv()

# Each test case:
# - question: what to ask
# - expected_source_keyword: a substring that should appear in the top retrieved URL
#   (set to None if the question is meant to be refused / out of scope)
# - should_refuse: True if the system should say "I don't have information..."
# - notes: optional context on why this case is included
TEST_CASES = [
    {
        "question": "How do I cancel a subscription?",
        "expected_source_keyword": ["cancelling-a-subscription", "pause-payment-collection-or-cancel"],
        "should_refuse": False,
        "notes": "Corpus has two overlapping cancellation FAQs; either is a valid retrieval.",
    },
    {
        "question": "How do I pause a subscription?",
        "expected_source_keyword": "pause-payment-collection",
        "should_refuse": False,
        "notes": "",
    },
    {
        "question": "What happens if a subscription payment fails?",
        "expected_source_keyword": "retry-schedules",
        "should_refuse": False,
        "notes": "",
    },
    {
        "question": "How does a subscription trial period affect MRR?",
        "expected_source_keyword": "trial-periods-on-monthly-recurring-revenue",
        "should_refuse": False,
        "notes": "",
    },
    {
        "question": "How do I determine when a subscription renews using webhooks?",
        "expected_source_keyword": "subscription-cycles-using-webhooks",
        "should_refuse": False,
        "notes": "",
    },
    {
        "question": "How do I add a one-time fee to a subscription?",
        "expected_source_keyword": ["one-time-fee-or-discount", "add-one-time-items-to-invoices"],
        "should_refuse": False,
        "notes": "Corpus has two overlapping one-time-charge FAQs; either is a valid retrieval.",
    },
    {
        "question": "What is a coconut?",
        "expected_source_keyword": None,
        "should_refuse": True,
        "notes": "Completely unrelated nonsense query",
    },
    {
        "question": "What is Stripe's refund policy?",
        "expected_source_keyword": None,
        "should_refuse": True,
        "notes": (
            "Known tricky case: corpus only has a narrow refund mention "
            "(currency proration in Adaptive Pricing), not a general refund policy. "
            "Ideal behavior is to refuse or scope the answer rather than "
            "presenting the narrow case as the general policy."
        ),
    },
    {
        "question": "What is Stripe's policy on chargebacks for physical goods?",
        "expected_source_keyword": None,
        "should_refuse": True,
        "notes": "Out of scope for the subscription FAQ corpus",
    },
    {
        "question": "How do I update the currency on a subscription?",
        "expected_source_keyword": "updating-subscription-currency",
        "should_refuse": False,
        "notes": "",
    },
]


def run_case(pc: Pinecone, groq_client: Groq, case: dict) -> dict:
    question = case["question"]
    index = pc.Index(INDEX_NAME)

    # Refusal gate stays dense-only (unchanged threshold/behavior from before hybrid search).
    query_vector = embed_query(pc, question)
    dense_matches = retrieve_chunks(index, query_vector, TOP_K)
    top_score = dense_matches[0]["score"] if dense_matches else 0
    top_url = dense_matches[0]["metadata"]["url"] if dense_matches else ""

    refused = top_score < SIMILARITY_THRESHOLD
    answer = None
    if not refused:
        # Retrieval-accuracy check reflects what's actually used for generation: the
        # fused dense+BM25 (RRF) result, not the dense-only pre-check above.
        ensemble_retriever = build_ensemble_retriever(pc, index)
        chunks = ensemble_retriever.invoke(question)[:TOP_K]
        top_url = chunks[0].metadata["url"] if chunks else top_url

        answer = generate_answer(groq_client, question, chunks)

        refusal_phrases = [
            "don't have information",
            "don't have a general",
            "don't have specific information",
            "not in my knowledge base",
            "not in the current knowledge base",
        ]
        if any(phrase in answer.lower() for phrase in refusal_phrases):
            refused = True

    # Scoring logic
    if case["should_refuse"]:
        passed = refused
    else:
        keywords = case["expected_source_keyword"]
        if isinstance(keywords, str):
            keywords = [keywords]
        passed = (not refused) and any(kw in top_url for kw in keywords)


    return {
        "question": question,
        "passed": passed,
        "refused": refused,
        "should_refuse": case["should_refuse"],
        "top_score": top_score,
        "top_url": top_url,
        "expected_keyword": case["expected_source_keyword"],
        "answer": answer,
        "notes": case["notes"],
    }


def main():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

    results = []
    for case in TEST_CASES:
        print(f"Running: {case['question']}")
        result = run_case(pc, groq_client, case)
        results.append(result)

    print("\n" + "=" * 70)
    print("EVAL RESULTS")
    print("=" * 70)

    passed_count = 0
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        if r["passed"]:
            passed_count += 1
        print(f"\n[{status}] {r['question']}")
        print(f"  top_score={r['top_score']:.3f}  refused={r['refused']}  expected_refuse={r['should_refuse']}")
        print(f"  top_url={r['top_url']}")
        if r["expected_keyword"]:
            print(f"  expected_keyword='{r['expected_keyword']}'")
        if r["notes"]:
            print(f"  note: {r['notes']}")

    total = len(results)
    print("\n" + "=" * 70)
    print(f"SCORE: {passed_count}/{total} passed ({passed_count / total * 100:.0f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()
