
import json
import os

from llm import _call_llm
from rag.retrieval import HybridRetriever


class RAGGenerator:

    def __init__(self, retriever=None):
        self.retriever = retriever or HybridRetriever()

        if retriever is None:
            try:
                self.retriever.load_index("tradevista_dynamic")
            except FileNotFoundError:
                self.retriever.load_index("tradevista")

    def _select_provider(self):
        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        if provider in ("gemini", "openai", "anthropic"):
            return provider
        return "gemini"

    def build_prompt(self, question, retrieved_chunks):

        context_parts = []

        for i, chunk in enumerate(retrieved_chunks, start=1):

            metadata = chunk.get("metadata", {})
            tier = metadata.get("source_tier", 1)
            credibility = (
                "Official company/regulatory source"
                if tier == 3
                else "Third-party source"
            )

            context_parts.append(
                f"""
SOURCE {i}
Company: {metadata.get('company', 'Unknown')}
Symbol: {metadata.get('symbol', 'Unknown')}
Document: {metadata.get('document_name', 'Unknown')}
Document type: {metadata.get('document_type', 'Unknown')}
Fiscal year: {metadata.get('fiscal_year', 'Unknown')}
Publication date: {metadata.get('publication_date') or 'Unknown'}
Source credibility: {credibility} (tier {tier})
Page: {metadata.get('page') or 'Not applicable'}
Section: {metadata.get('section', 'general')}
Source URL: {metadata.get('source_url', 'Unknown')}

Content:
{chunk['text']}
"""
            )

        context = "\n".join(context_parts)

        return f"""
You are TradeVista, an AI-powered financial research assistant.

Answer the user's question using ONLY the supplied document evidence.

USER QUESTION:
{question}

RETRIEVED DOCUMENT EVIDENCE:
{context}

INSTRUCTIONS:
1. Answer clearly and directly using concise Markdown formatting (headings/bullets where helpful).
2. Do not invent facts, figures or financial information.
3. Use the correct fiscal year and units.
4. If evidence is insufficient, explicitly say so.
5. Do not confuse standalone and consolidated figures.
6. Include source citations inline using bracketed source numbers like [1], [2].
7. Prioritize official company/regulatory sources (tier 3) over third-party commentary.
8. Distinguish facts from interpretation and note publication dates when relevant.
9. Do not provide personalized investment recommendations.
10. Cite only source numbers that appear in the supplied evidence.
11. Do not invent page numbers, URLs, document names or sections.
12. Cite HTML sources using their source number; page numbers
    are only applicable when the evidence provides a PDF page.

Return valid JSON in this format:

{{
    "answer": "Your detailed answer here.",
    "citations": [
        {{
            "source_number": 1
        }}
    ],
    "insufficient_evidence": false
}}
"""

    def ask(self, question, symbol=None, top_k=5, retrieved_chunks=None):

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if retrieved_chunks is None:
            retrieved_chunks = self.retriever.search(
                query=question,
                top_k=top_k,
                symbol=symbol,
                candidate_k=150
            )

        if not retrieved_chunks:
            return {
                "answer": "I could not find relevant information in the available documents.",
                "citations": [],
                "insufficient_evidence": True
            }

        prompt = self.build_prompt(
            question,
            retrieved_chunks
        )

        provider = self._select_provider()
        response = _call_llm(provider, prompt)

        if not isinstance(response, dict):
            raise ValueError("Invalid RAG response from LLM.")

        if not isinstance(response.get("answer"), str):
            raise ValueError("Missing answer in LLM response.")

        if not isinstance(response.get("citations"), list):
            raise ValueError("Invalid citations in LLM response.")

        # Enrich and deduplicate citations using actual document metadata.
        verified_citations = []
        citation_map = {}

        for citation in response["citations"]:

            if not isinstance(citation, dict):
                continue

            source_number = citation.get("source_number")

            if (
                not isinstance(source_number, int)
                or isinstance(source_number, bool)
            ):
                continue

            if not 1 <= source_number <= len(retrieved_chunks):
                continue

            source = retrieved_chunks[source_number - 1]
            metadata = source.get("metadata", {})

            source_url = metadata.get("source_url")
            page = metadata.get("page")
            tier = metadata.get("source_tier", 1)

            # Same URL and page means the same citation.
            citation_key = (source_url, page)

            if citation_key in citation_map:
                existing = verified_citations[citation_map[citation_key]]

                if source_number not in existing["source_numbers"]:
                    existing["source_numbers"].append(source_number)
                    existing["source_numbers"].sort()

                continue

            citation_data = {
                "source_number": source_number,
                "source_numbers": [source_number],
                "company": metadata.get("company", "Unknown"),
                "document": metadata.get("document_name", "Unknown"),
                "page": page,
                "section": metadata.get("section", "general"),
                "source_url": source_url,
                "source_tier": tier,
                "source_credibility": (
                    "Official" if tier == 3 else "Third-party"
                ),
                "publication_date": metadata.get("publication_date"),
            }

            citation_map[citation_key] = len(verified_citations)
            verified_citations.append(citation_data)

        verified_citations.sort(key=lambda item: item["source_number"])
        response["citations"] = verified_citations
        response["insufficient_evidence"] = bool(response.get("insufficient_evidence", False))

        return response

