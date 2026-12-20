
from rag.generator import RAGGenerator


def main():

    print("Initializing TradeVista RAG Generator...")

    rag = RAGGenerator()

    question = (
        "What were Infosys's revenue and net profit "
        "in FY2026?"
    )

    print("\nQuestion:", question)
    print("\nGenerating answer...\n")

    response = rag.ask(
        question=question,
        symbol="INFY",
        top_k=5
    )

    print("ANSWER:")
    print(response["answer"])

    print("\nCITATIONS:")
    for citation in response["citations"]:
        print(citation)

    print("\nInsufficient evidence:")
    print(response["insufficient_evidence"])


if __name__ == "__main__":
    main()
