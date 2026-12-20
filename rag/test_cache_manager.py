
from rag.document_fetcher import DocumentFetcher
from rag.cache_manager import DocumentCache

fetcher = DocumentFetcher()
cache = DocumentCache()

url = "https://www.ril.com/ar2023-24/risk-and-governance.html"

print("Checking cache...")

document = cache.get(url)

if document:
    print("CACHE HIT - Document loaded from cache.")
else:
    print("CACHE MISS - Fetching document from web.")

    document = fetcher.fetch(url)
    cache.save(document)

print("\nTITLE:", document["title"])
print("TYPE:", document["content_type"])
print("TEXT LENGTH:", len(document["text"]))

print("\nALL CACHED DOCUMENTS:")

for item in cache.list_cached_documents():
    print(item["title"], "|", item["content_type"])
