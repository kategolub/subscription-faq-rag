import requests
import xml.etree.ElementTree as ET

SITEMAP_URL = "https://support.stripe.com/sitemap.xml"
TOPIC_KEYWORDS = ["subscription"]


def get_sitemap_urls(sitemap_url: str) -> list[str]:
    """Fetch a sitemap XML and return all <loc> URLs found in it."""
    resp = requests.get(sitemap_url, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    ns = {"ns": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    return [elem.text for elem in root.findall(".//ns:loc", ns)]


def main():
    urls = get_sitemap_urls(SITEMAP_URL)
    print(f"{len(urls)} total pages found")

    faq_urls = [u for u in urls if "/questions/" in u]
    print(f"{len(faq_urls)} FAQ question pages found")

    filtered = [
        u for u in faq_urls
        if any(kw in u.lower() for kw in TOPIC_KEYWORDS)
    ]
    print(f"{len(filtered)} pages match {TOPIC_KEYWORDS}")

    with open("faq_urls.txt", "w") as f:
        for u in filtered:
            f.write(u + "\n")
    print("Saved to faq_urls.txt")

    print("\nAll matching URLs:")
    for u in filtered:
        print(" ", u)


if __name__ == "__main__":
    main()
    