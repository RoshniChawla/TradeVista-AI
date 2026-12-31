
from rag.pipeline import DynamicRAGPipeline


def test_rag_retrieval():

    print("\nInitializing Dynamic RAG Pipeline...")

    pipeline = DynamicRAGPipeline()

    symbol = "RELIANCE"

    question = (
        "What are the major business risks faced by "
        "Reliance Industries?"
    )

    print(f"\nTesting symbol: {symbol}")
    print(f"Question: {question}")

    result = pipeline.retrieve_evidence(
        symbol=symbol,
        question=question,
        top_k=10
    )

    # Validate response structure
    assert isinstance(result, dict), "Result must be a dictionary"

    required_fields = [
        "symbol",
        "company",
        "question",
        "chunks",
        "retrieval_mode",
        "sources_processed",
        "errors",
        "insufficient_evidence"
    ]

    for field in required_fields:
        assert field in result, f"Missing field: {field}"

    # Validate company information
    assert result["symbol"] == symbol
    assert result["company"], "Company name is missing"

    # Validate retrieved chunks
    chunks = result["chunks"]

    print("\nCOMPANY:", result["company"])
    print("CHUNKS RETRIEVED:", len(chunks))
    print("RETRIEVAL MODE:", result["retrieval_mode"])
    print("SOURCES PROCESSED:", result["sources_processed"])
    print("ERRORS:", result["errors"])

    if chunks:

        for i, chunk in enumerate(chunks, 1):

            print(f"\n--- EVIDENCE {i} ---")

            assert isinstance(chunk, dict), (
                "Each evidence chunk must be a dictionary"
            )

            metadata = chunk.get("metadata", {})

            print("Symbol:", metadata.get("symbol"))
            print("Company:", metadata.get("company"))
            print("Document:", metadata.get("document_name"))
            print("Section:", metadata.get("section"))
            print("Source:", metadata.get("source_url"))

            # Ensure retrieved evidence belongs to requested stock
            assert metadata.get("symbol") == symbol, (
                f"Unexpected symbol in evidence: "
                f"{metadata.get('symbol')}"
            )

            assert chunk.get("text"), "Evidence text is empty"

        assert result["insufficient_evidence"] is False

        print("\nSUCCESS: RAG retrieval returned valid evidence.")

    else:

        assert result["insufficient_evidence"] is True

        print(
            "\nWARNING: No evidence retrieved. "
            "Check source discovery, indexing and API configuration."
        )


if __name__ == "__main__":
    test_rag_retrieval()
