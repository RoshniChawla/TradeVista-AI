
from rag.ingestion import ingest_fetched_document


def test_ingestion():

    document = {
        "title": "Reliance Q3 FY26 Results",
        "source_url": "https://www.ril.com/example.pdf",
        "content_type": "pdf",
        "publication_date": "2026-01-16",
        "fetched_at": "2026-01-17T10:00:00+00:00",
        "text": "Financial Results Revenue growth and profit after tax.",
        "pages": [
            {
                "page": 1,
                "text": "Financial Results Revenue growth and profit after tax."
            },
            {
                "page": 2,
                "text": "Risk management and cybersecurity risks."
            }
        ]
    }

    chunks = ingest_fetched_document(
        document=document,
        symbol="RELIANCE",
        company="Reliance Industries",
        document_type="financial_results",
        source_tier=3
    )

    print("Chunks created:", len(chunks))

    for chunk in chunks:
        print("\nCHUNK:", chunk["text"])
        print("METADATA:", chunk["metadata"])

    assert len(chunks) > 0
    assert chunks[0]["metadata"]["publication_date"] == "2026-01-16"
    assert chunks[0]["metadata"]["fetched_at"] is not None

    print("\nIngestion test passed!")


if __name__ == "__main__":
    test_ingestion()
