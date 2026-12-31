
import json
import re
import pickle
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from rag.embeddings import EmbeddingModel

from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "knowledge_base" / "index"

RRF_K = 60


def tokenize(text):
    """Normalize text for financial keyword retrieval."""

    text = text.lower()

    # Normalize common financial terminology.
    text = re.sub(r"\bfy[\s-]*(\d{4})\b", r"fy\1", text)
    text = re.sub(r"\bfiscal year\b", "fy", text)
    text = re.sub(r"\brevenues\b", "revenue", text)
    text = re.sub(r"(?<!\w)profits\b", "profit", text)
    text = re.sub(r"\bearnings\b", "profit", text)
    text = re.sub(r"\bturnover\b", "revenue", text)

    return re.findall(r"[a-z0-9]+", text)

def detect_query_section(query):
    """Identify the document section most relevant to a query."""

    query = query.lower()

    # Check business segments before general financial performance.
  
    
    if any(term in query for term in [
    "business segment",
    "business segments",
    "segment revenue",
    "segment profit",
    "revenue distribution by segment",
    "revenue by segment",
    "segment-wise revenue",
    "segment wise revenue",
    "contribution of each segment",
    "revenue breakdown by segment"
]):
        return "business_segments"

    if any(term in query for term in [
        "revenue",
        "net profit",
        "profit before tax",
        "financial performance",
        "earnings",
        "income statement"
    ]):
        return "financial_performance"

    if any(term in query for term in [
        "financial position",
        "total assets",
        "total liabilities",
        "balance sheet"
    ]):
        return "financial_position"

    if any(term in query for term in [
        "risk",
        "risks",
        "cybersecurity",
        "risk management"
    ]):
        return "risk_management"

    if any(term in query for term in [
        "generative ai",
        "artificial intelligence",
        "agentic ai",
        "ai strategy"
    ]):
        return "ai_strategy"

    if any(term in query for term in [
        "future growth",
        "growth strategy",
        "strategic priorities",
        "business strategy"
    ]):
        return "business_strategy"

    return None



def calculate_relevance_bonus(query, text):
    """Give a small bonus to chunks containing query-specific terms."""

    query = query.lower()
    text = text.lower()

    bonus = 0

    if "business segment" in query or "business segments" in query:
        if "business segments" in text:
            bonus += 0.003

        if "revenue from operations" in text:
            bonus += 0.002

        if "segment profit" in text:
            bonus += 0.002

    if "net profit" in query:
        if "net profit" in text:
            bonus += 0.003

    if "revenue" in query:
        if "revenue from operations" in text:
            bonus += 0.002

    if "risk" in query:
        if "key / emerging risks" in text:
            bonus += 0.003

        if "enterprise risk management" in text:
            bonus += 0.002

    if "generative ai" in query:
        if "generative ai" in text:
            bonus += 0.003

    return bonus




def is_time_sensitive_query(query):
    """Identify queries that need recent evidence."""

    query = query.lower()

    keywords = [
        "latest", "current", "currently", "recent",
        "today", "this quarter", "this year",
        "latest results", "quarterly results",
        "recent announcements", "latest announcement",
        "current financial performance"
    ]

    return any(keyword in query for keyword in keywords)


def calculate_freshness_bonus(publication_date):
    """Give newer documents a small ranking advantage."""

    if not publication_date:
        return 0.0

    try:
        date_text = str(publication_date).strip()

        # Handle PDF metadata such as D:20260116182629+05'30'
        match = re.search(r"(?:D:)?(\d{4})(\d{2})(\d{2})", date_text)

        if match:
            document_date = datetime.strptime(
                "".join(match.groups()), "%Y%m%d"
            ).replace(tzinfo=timezone.utc)

        else:
            document_date = datetime.fromisoformat(
                date_text.replace("Z", "+00:00")
            )

            if document_date.tzinfo is None:
                document_date = document_date.replace(
                    tzinfo=timezone.utc
                )

        age_days = (
            datetime.now(timezone.utc) - document_date
        ).days

        if age_days < 0:
            return 0.0
        elif age_days <= 90:
            return 0.004
        elif age_days <= 365:
            return 0.002
        elif age_days <= 730:
            return 0.0005

        return 0.0

    except (ValueError, TypeError, OverflowError):
        return 0.0


class HybridRetriever:

    def __init__(self, embedding_model=None):

        self.embedding_model = embedding_model or EmbeddingModel()

        self.index = None
        self.documents = []
        self.bm25 = None
        self.tokenized_corpus = []

    def build_index(self, chunks):
        """Build FAISS and BM25 indexes."""

        if not chunks:
            raise ValueError("Cannot build an index with no chunks.")

        for item in chunks:
            if not item.get("text") or not isinstance(item["text"], str):
                raise ValueError("Every chunk must contain valid text.")

        self.documents = chunks
        self.tokenized_corpus = []

        texts = [item["text"] for item in chunks]

        embeddings = self.embedding_model.encode_documents(texts)

        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embedding count does not match chunk count.")

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.tokenized_corpus = [
            tokenize(text) for text in texts
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print(f"Indexed {len(chunks)} chunks.")
        print(f"Embedding dimension: {dimension}")
        
        


    def add_documents(self, new_chunks):
        """Incrementally add new chunks to FAISS and BM25."""

        if not new_chunks:
            return 0

        for chunk in new_chunks:
            if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise ValueError("Every chunk must contain valid text.")

        existing_ids = {
            chunk.get("chunk_id")
            for chunk in self.documents
        }

        unique_chunks = [
            chunk for chunk in new_chunks
            if chunk.get("chunk_id") not in existing_ids
        ]

        if not unique_chunks:
            print("No new chunks to index.")
            return 0

        texts = [chunk["text"] for chunk in unique_chunks]

        embeddings = self.embedding_model.encode_documents(texts)

        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])

        if embeddings.shape[1] != self.index.d:
            raise ValueError("Embedding dimension mismatch.")

        self.index.add(embeddings)

        self.documents.extend(unique_chunks)

        self.tokenized_corpus.extend(
            tokenize(text) for text in texts
        )

        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print(f"Added {len(unique_chunks)} new chunks.")
        print(f"Total indexed chunks: {len(self.documents)}")

        return len(unique_chunks)



    @staticmethod
    def _normalize_symbol(symbol):
        if not isinstance(symbol, str):
            return ""
        cleaned = symbol.strip().upper()
        for suffix in (".NS", ".BO"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[:-len(suffix)]
        return cleaned.strip()

    def save_index(self, name="tradevista"):
        """Save FAISS index, documents and BM25 tokens (JSON)."""

        if self.index is None:
            raise ValueError("Build an index before saving.")

        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(INDEX_DIR / f"{name}.faiss")
        )

        with open(
            INDEX_DIR / f"{name}_documents.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.documents,
                file,
                indent=2,
                ensure_ascii=False
            )

        with open(
            INDEX_DIR / f"{name}_bm25.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(self.tokenized_corpus, file)

        print(f"Index saved: {name}")

    def load_index(self, name="tradevista"):
        """Load an existing index without rebuilding embeddings."""

        faiss_path = INDEX_DIR / f"{name}.faiss"
        docs_path = INDEX_DIR / f"{name}_documents.json"
        bm25_json_path = INDEX_DIR / f"{name}_bm25.json"
        bm25_pkl_path = INDEX_DIR / f"{name}_bm25.pkl"

        if not (
            faiss_path.exists()
            and docs_path.exists()
            and (bm25_json_path.exists() or bm25_pkl_path.exists())
        ):
            raise FileNotFoundError(
                f"Index files not found for: {name}"
            )

        self.index = faiss.read_index(str(faiss_path))

        with open(docs_path, "r", encoding="utf-8") as file:
            self.documents = json.load(file)

        if bm25_json_path.exists():
            with open(bm25_json_path, "r", encoding="utf-8") as file:
                self.tokenized_corpus = json.load(file)
        else:
            # Backward compatibility for legacy locally generated pickle files.
            with open(bm25_pkl_path, "rb") as file:
                self.tokenized_corpus = pickle.load(file)

        if self.index.ntotal != len(self.documents):
            raise ValueError("FAISS and document counts do not match.")

        self.bm25 = BM25Okapi(self.tokenized_corpus)

        print(f"Loaded {len(self.documents)} chunks.")

    def search(
        self,
        query,
        top_k=5,
        symbol=None,
        document_type=None,
        candidate_k=50
    ):
        """Hybrid retrieval using semantic search and BM25 with RRF."""

        if self.index is None or self.bm25 is None:
            raise ValueError("Load or build the index first.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be positive.")

        query = query.strip()
        target_symbol = self._normalize_symbol(symbol) if symbol else None

        total = len(self.documents)
        if total == 0:
            return []

        def is_eligible(idx):
            metadata = self.documents[idx].get("metadata", {})
            if metadata.get("source_tier", 1) == 0:
                return False
            if target_symbol:
                doc_symbol = self._normalize_symbol(metadata.get("symbol", ""))
                if doc_symbol != target_symbol:
                    return False
            if document_type:
                if metadata.get("document_type") != document_type:
                    return False
            return True

        eligible_indices = [idx for idx in range(total) if is_eligible(idx)]
        if not eligible_indices:
            return []

        eligible_set = set(eligible_indices)
        effective_candidate_k = min(candidate_k, len(eligible_indices))

        # Search full index when filters are active so smaller companies aren't starved out.
        faiss_k = total if (target_symbol or document_type) else min(candidate_k, total)

        # FAISS semantic retrieval.
        query_vector = self.embedding_model.encode_query(query)
        distances, indices = self.index.search(query_vector, faiss_k)

        semantic_ranks = {}
        rank = 1
        for idx in indices[0]:
            idx = int(idx)
            if idx < 0 or idx not in eligible_set:
                continue
            semantic_ranks[idx] = rank
            rank += 1
            if rank > effective_candidate_k:
                break

        # BM25 keyword retrieval.
        query_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)

        eligible_scored = [
            (idx, float(bm25_scores[idx]))
            for idx in eligible_indices
            if bm25_scores[idx] > 0
        ]
        eligible_scored.sort(key=lambda pair: pair[1], reverse=True)

        keyword_ranks = {
            idx: rank + 1
            for rank, (idx, _) in enumerate(eligible_scored[:effective_candidate_k])
        }

        # Reciprocal Rank Fusion.
        all_candidates = set(semantic_ranks) | set(keyword_ranks)

        combined_scores = {}
        for idx in all_candidates:
            score = 0.0
            semantic_rank = semantic_ranks.get(idx)
            keyword_rank = keyword_ranks.get(idx)
            if semantic_rank is not None:
                score += 1.0 / (RRF_K + semantic_rank)
            if keyword_rank is not None:
                score += 1.0 / (RRF_K + keyword_rank)
            combined_scores[idx] = score

        desired_section = detect_query_section(query)
        time_sensitive = is_time_sensitive_query(query)

        source_bonus = {
            3: 0.006,
            1: 0.0,
            0: -0.01,
        }

        computed_scores = {}
        for idx in all_candidates:
            document = self.documents[idx]
            metadata = document.get("metadata", {})

            score = combined_scores[idx] + calculate_relevance_bonus(
                query, document["text"]
            )

            freshness = calculate_freshness_bonus(
                metadata.get("publication_date")
            )
            score += freshness * (1.5 if time_sensitive else 0.5)

            source_tier = metadata.get("source_tier", 1)
            score += source_bonus.get(source_tier, -0.01)

            computed_scores[idx] = score

        section_matches = []
        other_matches = []
        for idx in all_candidates:
            metadata = self.documents[idx].get("metadata", {})
            if desired_section and metadata.get("section") == desired_section:
                section_matches.append(idx)
            else:
                other_matches.append(idx)

        section_matches.sort(key=lambda idx: computed_scores[idx], reverse=True)
        other_matches.sort(key=lambda idx: computed_scores[idx], reverse=True)

        ranked = section_matches + other_matches

        results = []
        for idx in ranked[:top_k]:
            document = self.documents[idx]
            metadata = document.get("metadata", {})

            results.append({
                "chunk_id": document.get("chunk_id"),
                "text": document["text"],
                "metadata": metadata,
                "retrieval_score": computed_scores[idx],
                "semantic_rank": semantic_ranks.get(idx),
                "keyword_rank": keyword_ranks.get(idx),
            })

        return results
