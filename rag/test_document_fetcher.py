
from rag.document_fetcher import DocumentFetcher

fetcher = DocumentFetcher()

url = "https://www.ril.com/sites/default/files/2026-01/Presentation_for_RIL_Analyst_Meeting_v1.pdf"

print("Fetching PDF...\n")

try:
    result = fetcher.fetch(url)

    print("TITLE:", result["title"])
    print("PUBLICATION DATE:", result.get("publication_date"))
    print("TYPE:", result["content_type"])
    print("SOURCE:", result["source_url"])
    print("PAGES EXTRACTED:", len(result["pages"]))
    print("TOTAL TEXT LENGTH:", len(result["text"]))
    print("LOCAL PDF:", result.get("local_path"))

    print("\nFIRST PAGE PREVIEW:\n")

    if result["pages"]:
        print(result["pages"][0]["text"][:1500])

except Exception as e:
    print("ERROR:", str(e))
