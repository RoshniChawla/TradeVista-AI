
from rag.pipeline import DynamicRAGPipeline

pipeline = DynamicRAGPipeline(max_sources=3)

result = pipeline.ask(
    symbol="RELIANCE",
    question="What are the major business risks faced by Reliance Industries?",
    top_k=5
)

print("\n" + "=" * 60)
print("TRADEVISTA DYNAMIC RAG RESULT")
print("=" * 60)

print("\nANSWER:\n")
print(result["answer"])

print("\nCITATIONS:\n")

for citation in result.get("citations", []):
    print(citation)

print("\nINSUFFICIENT EVIDENCE:", result["insufficient_evidence"])
print("SOURCES PROCESSED:", result.get("sources_processed"))
print("ERRORS:", result.get("errors"))
