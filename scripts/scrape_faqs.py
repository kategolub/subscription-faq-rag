from playwright.sync_api import sync_playwright
import time
import json
from pathlib import Path

INPUT_FILE = "faq_urls.txt"
OUTPUT_DIR = Path("raw_docs")
OUTPUT_FILE = OUTPUT_DIR / "subscription_faqs.json"
DELAY_SECONDS = 1


def load_urls(path: str) -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def scrape_page(page, url: str) -> dict:
    page.goto(url, wait_until="networkidle")

    main = page.query_selector("main") or page.query_selector("article")
    text = main.inner_text() if main else ""

    title_el = page.query_selector("h1")
    title = title_el.inner_text() if title_el else url

    return {"url": url, "title": title, "text": text}


def main():
    urls = load_urls(INPUT_FILE)
    print(f"{len(urls)} URLs loaded")

    OUTPUT_DIR.mkdir(exist_ok=True)
    results = []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()

        for i, url in enumerate(urls, 1):
            print(f"[{i}/{len(urls)}] Scraping {url}")
            try:
                doc = scrape_page(page, url)
                if len(doc["text"]) < 100:
                    print(f"  ⚠ Warning: very short content ({len(doc['text'])} chars) — check manually")
                results.append(doc)
            except Exception as e:
                print(f"  ✗ Failed: {e}")
            time.sleep(DELAY_SECONDS)

        browser.close()

    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {len(results)} documents to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
    