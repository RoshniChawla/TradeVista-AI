
from datetime import datetime, timezone
from pathlib import Path
import threading

from rag.source_discovery import SourceDiscovery
from rag.document_fetcher import DocumentFetcher
from rag.cache_manager import DocumentCache
from rag.ingestion import ingest_fetched_document
from rag.retrieval import HybridRetriever
from rag.generator import RAGGenerator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "knowledge_base" / "index"

# Keep dynamic data separate from the old static index.
DYNAMIC_INDEX_NAME = "tradevista_dynamic"


class DynamicRAGPipeline:

    def __init__(self, max_sources=3):
        self._lock = threading.RLock()

        self.discovery = SourceDiscovery()
        self.fetcher = DocumentFetcher()
        self.cache = DocumentCache()

        self.retriever = HybridRetriever()

        self._load_dynamic_index()

        self.generator = RAGGenerator(
            retriever=self.retriever
        )

        self.max_sources = max_sources

    @staticmethod
    def _normalize_symbol(symbol):
        if not isinstance(symbol, str):
            return ""
        cleaned = symbol.strip().upper()
        for suffix in (".NS", ".BO"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[:-len(suffix)]
        return cleaned.strip()

    def _load_dynamic_index(self):
        """Load the persistent dynamic index when available (supports JSON or legacy pickle BM25)."""

        faiss_path = INDEX_DIR / f"{DYNAMIC_INDEX_NAME}.faiss"
        docs_path = INDEX_DIR / f"{DYNAMIC_INDEX_NAME}_documents.json"
        bm25_json = INDEX_DIR / f"{DYNAMIC_INDEX_NAME}_bm25.json"
        bm25_pkl = INDEX_DIR / f"{DYNAMIC_INDEX_NAME}_bm25.pkl"

        if faiss_path.exists() and docs_path.exists() and (bm25_json.exists() or bm25_pkl.exists()):
            with self._lock:
                self.retriever.load_index(DYNAMIC_INDEX_NAME)
            print("Dynamic index loaded.")
        else:
            print("No dynamic index found. Starting with an empty index.")

    def _process_source(self, source, company):
        """Fetch or reuse a cached source and ingest its content (falls back to Tavily snippet if fetch fails)."""

        url = source["url"]

        print(f"\nProcessing: {source.get('title', url)}")

        # Check whether this URL already has fresh cached content.
        document = self.cache.get(url)

        if document:
            print("Cache hit.")
        else:
            print("Cache miss. Fetching source...")
            try:
                document = self.fetcher.fetch(url)
                self.cache.save(document)
            except Exception as fetch_err:
                snippet = (source.get("snippet") or "").strip()
                if len(snippet) >= 60:
                    print(f"Fetch failed ({fetch_err}); falling back to Tavily snippet.")
                    document = {
                        "title": source.get("title") or url,
                        "source_url": url,
                        "content_type": "web_snippet",
                        "fetched_at": datetime.now(timezone.utc).isoformat(),
                        "publication_date": source.get("published_date"),
                        "text": snippet,
                        "pages": [],
                    }
                else:
                    raise

        # Fallback to discovery published_date if fetcher didn't extract one.
        if not document.get("publication_date") and source.get("published_date"):
            document = dict(document)
            document["publication_date"] = source["published_date"]

        # Convert HTML/PDF/snippet into standardized chunks.
        chunks = ingest_fetched_document(
            document=document,
            symbol=company["symbol"],
            company=company["name"],
            document_type="research_document",
            source_tier=source.get("source_tier", 1)
        )

        # Add only chunks that are not already indexed (thread-safe).
        with self._lock:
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

    def _discover_and_index(self, symbol, company, question):
        """Run web discovery if configured; degrade gracefully to cache otherwise."""
        processed = 0
        errors = []

        if not self.discovery.is_configured():
            errors.append(
                "Web discovery skipped: TAVILY_API_KEY is not configured. Using cached documents only."
            )
            return processed, errors

        try:
            sources = self.discovery.discover(
                symbol=symbol,
                question=question,
                company=company,
            )
        except Exception as error:
            errors.append(f"Source discovery failed: {error}")
            return processed, errors

        # Try top-ranked candidates until max_sources succeed (up to 2x attempts).
        for source in sources[:self.max_sources * 2]:
            if processed >= self.max_sources:
                break
            try:
                self._process_source(source, company)
                processed += 1
            except Exception as error:
                errors.append(
                    f"Could not process {source.get('url', '')}: {error}"
                )

        if processed > 0:
            with self._lock:
                if self.retriever.index is not None:
                    self.retriever.save_index(DYNAMIC_INDEX_NAME)

        return processed, errors

    def retrieve_evidence(self, symbol, question, top_k=10):
        """Retrieve a shared evidence bundle for multi-agent analysis."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()
        company = self.discovery.resolve_company(symbol)
        resolved_symbol = company["symbol"]

        # First, retrieve existing indexed evidence.
        cached_results = []

        with self._lock:
            if self.retriever.index is not None:
                cached_results = self.retriever.search(
                    query=question,
                    top_k=top_k,
                    symbol=resolved_symbol,
                    candidate_k=150
                )

        needs_fresh = self._needs_fresh_discovery(question)

        processed = 0
        errors = []
        retrieval_mode = "cache"

        # Discover more sources when evidence is insufficient
        # or the question explicitly requires fresh information.
        if len(cached_results) < top_k or needs_fresh:
            processed, errors = self._discover_and_index(resolved_symbol, company, question)
            if processed > 0:
                retrieval_mode = "cache_and_discovery"
                with self._lock:
                    if self.retriever.index is not None:
                        results = self.retriever.search(
                            query=question,
                            top_k=top_k,
                            symbol=resolved_symbol,
                            candidate_k=150
                        )
                    else:
                        results = []
            else:
                results = cached_results
        else:
            results = cached_results

        return {
            "symbol": resolved_symbol,
            "company": company["name"],
            "question": question,
            "chunks": results,
            "retrieval_mode": retrieval_mode,
            "sources_processed": processed,
            "errors": errors,
            "insufficient_evidence": len(results) == 0
        }

    def ask(self, symbol, question, top_k=5, force_live=False):
        """Cache-first dynamic RAG workflow with optional forced live Tavily web discovery."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = question.strip()
        company = self.discovery.resolve_company(symbol)
        resolved_symbol = company["symbol"]

        print(f"\nCompany: {company['name']} ({resolved_symbol})")
        print(f"Question: {question}")

        # 1. Search existing indexed evidence first.
        cached_results = []

        with self._lock:
            if self.retriever.index is not None:
                cached_results = self.retriever.search(
                    query=question,
                    top_k=top_k,
                    symbol=resolved_symbol,
                    candidate_k=150
                )

        print(f"\nCached relevant chunks found: {len(cached_results)}")

        # 2. Reuse cached evidence when sufficient and live refresh isn't required.
        needs_fresh_discovery = force_live or self._needs_fresh_discovery(question)

        if len(cached_results) >= top_k and not needs_fresh_discovery:
            print("Using existing indexed evidence.")

            result = self.generator.ask(
                question=question,
                symbol=resolved_symbol,
                top_k=top_k,
                retrieved_chunks=cached_results
            )

            result["symbol"] = resolved_symbol
            result["company"] = company["name"]
            result["retrieval_mode"] = "cache"
            result["sources_processed"] = 0
            result["errors"] = []

            return result

        # 3. Discover live sources via Tavily when configured.
        print("\nDiscovering live sources...")

        processed, errors = self._discover_and_index(resolved_symbol, company, question)

        # 4. Re-search only if new sources were added; otherwise reuse cached_results.
        if processed > 0:
            with self._lock:
                if self.retriever.index is not None:
                    final_chunks = self.retriever.search(
                        query=question,
                        top_k=top_k,
                        symbol=resolved_symbol,
                        candidate_k=150
                    )
                else:
                    final_chunks = []
            retrieval_mode = "live_web_and_cache" if cached_results else "live_web"
        else:
            final_chunks = cached_results
            retrieval_mode = "cache" if cached_results else "web_discovery"

        # 5. Verify custom company actually appeared in evidence; otherwise ask for clarification.
        if company.get("is_custom") and final_chunks:
            if not any(self._chunk_mentions_company(chunk, company) for chunk in final_chunks):
                return {
                    "symbol": None,
                    "company": None,
                    "answer": (
                        f"I couldn't find reliable information about \"{company['name']}\". "
                        "Could you double-check the spelling or clarify which company you mean?"
                    ),
                    "citations": [],
                    "insufficient_evidence": True,
                    "needs_clarification": True,
                    "company_not_found": True,
                    "retrieval_mode": retrieval_mode,
                    "sources_processed": processed,
                    "errors": errors,
                }

        # 6. Generate grounded answer.
        if not final_chunks:
            if self.discovery.is_configured():
                return {
                    "symbol": None,
                    "company": None,
                    "answer": (
                        f"I couldn't find any verified company or web sources matching \"{company['name']}\". "
                        "Could you double-check the spelling or tell me which company you mean?"
                    ),
                    "citations": [],
                    "insufficient_evidence": True,
                    "needs_clarification": True,
                    "company_not_found": True,
                    "retrieval_mode": retrieval_mode,
                    "sources_processed": processed,
                    "errors": errors,
                }
            return {
                "symbol": resolved_symbol,
                "company": company["name"],
                "answer": (
                    f"No usable cached evidence was found for \"{company['name']}\". "
                    "Configure TAVILY_API_KEY in .env to enable live website search, "
                    "or clarify which tracked company you mean."
                ),
                "citations": [],
                "insufficient_evidence": True,
                "needs_clarification": False,
                "company_not_found": False,
                "retrieval_mode": retrieval_mode,
                "sources_processed": processed,
                "errors": errors,
            }

        result = self.generator.ask(
            question=question,
            symbol=resolved_symbol,
            top_k=top_k,
            retrieved_chunks=final_chunks,
            company_name=company["name"],
        )

        if result.get("company_not_found"):
            return {
                "symbol": None,
                "company": None,
                "answer": result.get("answer") or (
                    f"I couldn't verify a company matching \"{company['name']}\". "
                    "Which company did you mean?"
                ),
                "citations": [],
                "insufficient_evidence": True,
                "needs_clarification": True,
                "company_not_found": True,
                "retrieval_mode": retrieval_mode,
                "sources_processed": processed,
                "errors": errors,
            }

        result["symbol"] = resolved_symbol
        result["company"] = company["name"]
        result["retrieval_mode"] = retrieval_mode
        result["sources_processed"] = processed
        result["errors"] = errors
        result["needs_clarification"] = False

        return result

    @staticmethod
    def _chunk_mentions_company(chunk, company):
        """Verify that retrieved evidence genuinely references the requested custom company."""
        if not isinstance(chunk, dict):
            return False
        metadata = chunk.get("metadata") or {}
        haystack = " ".join([
            str(metadata.get("document_name") or ""),
            str(metadata.get("source_url") or ""),
            str(chunk.get("text") or ""),
        ]).lower()

        name = (company.get("name") or "").strip().lower()
        sym = (company.get("symbol") or "").strip().lower()
        ignore = {"inc", "ltd", "limited", "corp", "corporation", "plc", "co", "company", "group", "holdings", "the"}
        tokens = [t for t in name.replace(".", " ").replace(",", " ").split() if len(t) >= 3 and t not in ignore]

        if name and name in haystack:
            return True
        if sym and len(sym) >= 3 and sym in haystack:
            return True
        if tokens and all(token in haystack for token in tokens):
            return True
        if len(tokens) >= 2 and sum(1 for token in tokens if token in haystack) >= max(1, len(tokens) - 1):
            return True
        return False

    def chat(self, question, history=None, last_company=None, symbol=None, top_k=5, force_live=False):
        """
        Natural-language conversational entry point.
        If `symbol` is explicitly provided, researches that company directly.
        Otherwise extracts the target company from `question` (using conversation context
        for follow-ups) and asks for clarification when ambiguous or not found.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please enter a question.")

        question = question.strip()

        if symbol and isinstance(symbol, str) and symbol.strip():
            res = self.ask(symbol=symbol.strip(), question=question, top_k=top_k, force_live=force_live)
            res.setdefault("intent", "company_research")
            return res

        understanding = self.generator.understand_query(
            question=question,
            history=history,
            last_company=last_company,
            universe=self.discovery.universe,
        )
        intent = understanding.get("intent", "clarify_company")
        extracted_company = understanding.get("company_name") or understanding.get("symbol_hint")

        if intent != "company_research" or understanding.get("needs_clarification") or not extracted_company:
            reply = understanding.get("reply") or (
                "Which company would you like me to research? You can ask naturally — for example, "
                "\"What are the latest financials for Infosys?\" or \"Tell me about NVIDIA.\""
            )
            return {
                "symbol": None,
                "company": None,
                "intent": intent,
                "answer": reply,
                "citations": [],
                "retrieval_mode": "conversational",
                "sources_processed": 0,
                "errors": [],
                "insufficient_evidence": False,
                "needs_clarification": intent != "general_finance",
                "company_not_found": False,
            }

        res = self.ask(
            symbol=extracted_company,
            question=question,
            top_k=top_k,
            force_live=force_live,
        )
        res["intent"] = intent
        return res
