# Subscription FAQ RAG

A retrieval-augmented generation (RAG) pipeline over Stripe's subscription support FAQs. It scrapes FAQ pages from `support.stripe.com`, chunks and embeds them, and stores them in a Pinecone vector index for retrieval.

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management (Python >=3.14).

```bash
uv sync
```

Create a `.env` file in the project root with:

```
PINECONE_API_KEY=...
GROQ_API_KEY=...
```

## Usage

Run the ingestion pipeline scripts in order, each consuming the previous step's output:

```bash
uv run python scripts/get_urls.py      # scrapes Stripe's sitemap -> faq_urls.txt
uv run python scripts/scrape_faqs.py   # scrapes each FAQ page -> raw_docs/subscription_faqs.json
uv run python scripts/build_index.py   # chunks, embeds, and upserts into Pinecone
```

Then query the index:

```bash
uv run python scripts/query.py "How do I cancel a subscription?"   # one-off question
uv run python scripts/query.py                                     # interactive prompt loop
```

### `scripts/get_urls.py`
Fetches Stripe's sitemap, filters for `/questions/` pages matching `TOPIC_KEYWORDS` (currently `["subscription"]`), and writes matching URLs to `faq_urls.txt`.

### `scripts/scrape_faqs.py`
Reads `faq_urls.txt` and uses Playwright (headless Chromium) to visit each URL, extracting the main article text and title. Results are saved to `raw_docs/subscription_faqs.json`. Includes a delay between requests and flags pages with suspiciously short content.

### `scripts/build_index.py`
Reads `raw_docs/subscription_faqs.json`, chunks each document's text, embeds the chunks using Pinecone's hosted inference API (`llama-text-embed-v2`), creates the `subscription-faqs` Pinecone index if needed, and upserts the vectors.

### `scripts/query.py`
Embeds a user question with the same Pinecone embedding model, retrieves the top-K (default 4) most similar chunks from the `subscription-faqs` index, and passes them as context to a Groq-hosted LLM (`llama-3.3-70b-versatile`) to generate a grounded answer with cited source URLs. Accepts a question as a CLI argument for a one-off query, or runs an interactive prompt loop if no argument is given.

## Status

The pipeline covers end-to-end RAG: scraping, indexing, retrieval, and generation. `main.py` and `document_loaders.py` are early scratch files exploring LangChain document loaders and chat models, not yet wired into the pipeline.
