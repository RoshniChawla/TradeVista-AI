
from pathlib import Path
import json

from rag.retrieval import HybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = PROJECT_ROOT / "knowledge_base" / "index" / "INFY_chunks.json"


def main():
    print("Loading Infosys document chunks...")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"Loaded {len(chunks)} chunks.")

    print("\nBuilding hybrid search index...")

    retriever = HybridRetriever()
    retriever.build_index(chunks)
    retriever.save_index("tradevista")

    print("\nIndex built and saved successfully!")

    # Test retrieval with different financial questions
    test_queries = [
        "What are Infosys's major business segments?",
        "What is Infosys doing in generative AI?",
        "What are the major risks faced by Infosys?",
        "What was Infosys's revenue and financial performance?",
        "What is Infosys's strategy for future growth?",
    ]

    for query in test_queries:
        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("=" * 80)

        results = retriever.search(
            query=query,
            top_k=3,
            symbol="INFY"
        )

        for i, result in enumerate(results, start=1):
            metadata = result["metadata"]

            print(f"\nResult {i}")
            print("Page:", metadata["page"])
            print("Score:", round(result["retrieval_score"], 5))
            print("Text:", result["text"][:350])


if __name__ == "__main__":
    main()
