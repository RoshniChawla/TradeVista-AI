
from rag.retrieval import HybridRetriever


def main():

    print("Loading existing TradeVista index...")

    retriever = HybridRetriever()
    retriever.load_index("tradevista")

    queries = [
        "What are Infosys's major business segments?",
        "What was Infosys's revenue and net profit in FY2026?",
        "What are the major risks faced by Infosys?",
        "What is Infosys's generative AI strategy?"
    ]

    for query in queries:

        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("=" * 80)

        results = retriever.search(
    query=query,
    top_k=5,
    symbol="INFY",
    candidate_k=150
)

        for i, result in enumerate(results, 1):

            print(f"\nResult {i}")
            print("Page:", result["metadata"]["page"])
            print("Score:", round(result["retrieval_score"], 5))
            print("Text:", result["text"][:500])


if __name__ == "__main__":
    main()
