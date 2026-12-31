
from pathlib import Path

from rag.source_discovery import SourceDiscovery
from rag.document_fetcher import DocumentFetcher
from rag.cache_manager import DocumentCache
from rag.ingestion import ingest_fetched_document
from rag.retrieval import HybridRetriever
from rag.generator import RAGGenerator
import re


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "knowledge_base" / "index"

# Keep dynamic data separate from the old static index.
DYNAMIC_INDEX_NAME = "tradevista_dynamic"


class DynamicRAGPipeline:

    def __init__(self, max_sources=3):

        self.discovery = SourceDiscovery()
        self.fetcher = DocumentFetcher()
        self.cache = DocumentCache()

        self.retriever = HybridRetriever()

        self._load_dynamic_index()

        self.generator = RAGGenerator(
            retriever=self.retriever
        )

        self.max_sources = max_sources

    def _load_dynamic_index(self):
        """Load the persistent dynamic index when available."""

        index_files = [
            INDEX_DIR / f"{DYNAMIC_INDEX_NAME}.faiss",
            INDEX_DIR / f"{DYNAMIC_INDEX_NAME}_documents.json",
            INDEX_DIR / f"{DYNAMIC_INDEX_NAME}_bm25.pkl"
        ]

        if all(path.exists() for path in index_files):
            self.retriever.load_index(DYNAMIC_INDEX_NAME)
            print("Dynamic index loaded.")
        else:
            print("No dynamic index found. Starting with an empty index.")

    def _process_source(self, source, company):
        """Fetch or reuse a cached source and ingest its content."""

        url = source["url"]

        print(f"\nProcessing: {source.get('title', url)}")

        # Check whether this URL already has fresh cached content.
        document = self.cache.get(url)

        if document:
            print("Cache hit.")
        else:
            print("Cache miss. Fetching source...")

            document = self.fetcher.fetch(url)

            self.cache.save(document)

        # Convert HTML/PDF into standardized chunks.
        chunks = ingest_fetched_document(
            document=document,
            symbol=company["symbol"],
            company=company["name"],
            document_type="research_document",
            source_tier=source.get("source_tier", 1)
        )

        # Add only chunks that are not already indexed.
        added = self.retriever.add_documents(chunks)

        print(f"Chunks generated: {len(chunks)}")
        print(f"New chunks indexed: {added}")

        return len(chunks)
    
    
    def _needs_fresh_discovery(self, question):
            """Check whether a query requires fresh web discovery."""

            question_lower = question.lower()

            freshness_terms = [
                "latest",
                "current",
                "currently",
                "recent",
                "today",
                "this quarter",
                "this year",
                "latest results",
                "quarterly results",
                "recent announcements",
                "latest announcement",
                "current financial performance"
            ]

            return any(
                term in question_lower
                for term in freshness_terms
            )



    def retrieve_evidence(self, symbol, question, top_k=10):
        """Retrieve a shared evidence bundle for multi-agent analysis."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        symbol = symbol.strip().upper()
        question = question.strip()

        company = self.discovery.get_company(symbol)

        # First, retrieve existing indexed evidence.
        cached_results = []

        if self.retriever.index is not None:
            cached_results = self.retriever.search(
                query=question,
                top_k=top_k,
                symbol=symbol,
                candidate_k=150
            )

        needs_fresh = self._needs_fresh_discovery(question)

        processed = 0
        errors = []
        retrieval_mode = "cache"

        # Discover more sources when evidence is insufficient
        # or the question explicitly requires fresh information.
        if len(cached_results) < top_k or needs_fresh:

            retrieval_mode = "cache_and_discovery"

            sources = self.discovery.discover(
                symbol=symbol,
                question=question
            )

            for source in sources[:self.max_sources]:
                try:
                    self._process_source(source, company)
                    processed += 1
                except Exception as error:
                    errors.append(
                        f"Could not process {source.get('url', '')}: {error}"
                    )

            if self.retriever.index is not None:
                self.retriever.save_index(DYNAMIC_INDEX_NAME)

        # Retrieve the final shared evidence bundle.
        results = []

        if self.retriever.index is not None:
            results = self.retriever.search(
                query=question,
                top_k=top_k,
                symbol=symbol,
                candidate_k=150
            )

        return {
            "symbol": symbol,
            "company": company["name"],
            "question": question,
            "chunks": results,
            "retrieval_mode": retrieval_mode,
            "sources_processed": processed,
            "errors": errors,
            "insufficient_evidence": len(results) == 0
        }

    
    def ask(self, symbol, question, top_k=5):
        """Cache-first dynamic RAG workflow."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        symbol = symbol.strip().upper()
        company = self.discovery.get_company(symbol)

        print(f"\nCompany: {company['name']}")
        print(f"Question: {question}")

        # 1. Search existing indexed evidence first.
        cached_results = []

        if self.retriever.index is not None:
            cached_results = self.retriever.search(
                query=question,
                top_k=top_k,
                symbol=symbol,
                candidate_k=150
            )

        print(f"\nCached relevant chunks found: {len(cached_results)}")

        # 2. Reuse cached evidence when sufficient.
        # Otherwise discover additional sources.
        needs_fresh_discovery = self._needs_fresh_discovery(question)

        if len(cached_results) >= top_k and not needs_fresh_discovery:
            print("Using existing indexed evidence.")

            result = self.generator.ask(
                question=question,
                symbol=symbol,
                top_k=top_k
            )

            result["retrieval_mode"] = "cache"
            result["sources_processed"] = 0
            result["errors"] = []

            return result

        # 3. Discover additional sources.
        print("\nDiscovering additional sources...")

        sources = self.discovery.discover(
            symbol=symbol,
            question=question
        )

        processed = 0
        errors = []

        for source in sources[:self.max_sources]:
            try:
                self._process_source(source, company)
                processed += 1

            except Exception as error:
                message = (
                    f"Could not process {source.get('url', '')}: {error}"
                )
                print(message)
                errors.append(message)

        # 4. Persist updated index.
        if self.retriever.index is not None:
            self.retriever.save_index(DYNAMIC_INDEX_NAME)

        # 5. Generate grounded answer.
        if self.retriever.index is None:
            return {
                "answer": "No usable document evidence was found.",
                "citations": [],
                "insufficient_evidence": True,
                "retrieval_mode": "web_discovery",
                "sources_processed": processed,
                "errors": errors
            }

        result = self.generator.ask(
            question=question,
            symbol=symbol,
            top_k=top_k
        )

        result["retrieval_mode"] = "cache_and_discovery"
        result["sources_processed"] = processed
        result["errors"] = errors

        return result
