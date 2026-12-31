
import re
import hashlib
from datetime import datetime, timezone


def clean_text(text: str) -> str:
    """Clean extracted text while preserving meaningful content."""

    text = text.replace("\x00", " ")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def detect_section(text: str) -> str:
    """Identify the broad financial or business section."""

    text_lower = text.lower()

    section_patterns = {
        "financial_performance": [
            "financial performance",
            "revenue from operations",
            "profit before tax",
            "net profit",
            "profit after tax",
            "income statement",
            "financial results",
            "revenue growth"
        ],
        "business_segments": [
            "business segments",
            "segment revenue",
            "segment profit",
            "segment reporting",
            "revenue by segment"
        ],
        "financial_position": [
            "financial position",
            "total assets",
            "total liabilities",
            "balance sheet",
            "net current assets"
        ],
        "risk_management": [
            "enterprise risk management",
            "risk management framework",
            "cybersecurity risks",
            "principal risks",
            "risk factors",
            "key risks"
        ],
        "ai_strategy": [
            "generative ai",
            "artificial intelligence",
            "ai-first",
            "agentic ai",
            "machine learning"
        ],
        "business_strategy": [
            "strategy for growth",
            "strategic priorities",
            "business strategy",
            "future growth",
            "strategic outlook"
        ]
    }

    matches = {}

    for section, keywords in section_patterns.items():
        count = sum(
            1 for keyword in keywords
            if keyword in text_lower
        )

        if count:
            matches[section] = count

    if not matches:
        return "general"

    return max(matches, key=matches.get)


def split_into_chunks(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> list:
    """Split text into overlapping word-based chunks."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks



def ingest_fetched_document(
    document: dict,
    symbol: str,
    company: str,
    document_type: str = "research_document",
    fiscal_year: str = None,
    source_tier: int = 1
) -> list:
    """
    Convert dynamically fetched HTML or PDF documents
    into standardized RAG chunks with date metadata.
    """

    symbol = symbol.strip().upper()
    
    if source_tier not in (0, 1, 3):
        raise ValueError(f"Invalid source tier: {source_tier}")

    if not symbol:
        raise ValueError("Stock symbol cannot be empty.")

    if not document.get("text", "").strip():
        raise ValueError("Document contains no extractable text.")

    source_url = document.get("source_url")
    title = document.get("title", "Untitled document")

    publication_date = document.get("publication_date")
    fetched_at = document.get("fetched_at")

    document_hash = hashlib.sha256(
        document["text"].encode("utf-8")
    ).hexdigest()

    if document.get("content_type") == "pdf" and document.get("pages"):
        pages = document["pages"]
    else:
        pages = [{
            "page": None,
            "text": document["text"]
        }]

    chunks = []

    for page_data in pages:

        page_number = page_data.get("page")
        text = clean_text(page_data.get("text", ""))

        if not text:
            continue

        page_chunks = split_into_chunks(text)

        for chunk_index, chunk_text in enumerate(page_chunks):

            chunk_id = hashlib.sha256(
                f"{symbol}:{document_hash}:{page_number}:{chunk_index}".encode()
            ).hexdigest()[:16]

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "symbol": symbol,
                    "company": company,
                    "document_name": title,
                    "document_type": document_type,
                    "fiscal_year": fiscal_year,
                    "publication_date": publication_date,
                    "fetched_at": fetched_at,
                    "section": detect_section(chunk_text),
                    "page": page_number,
                    "source_url": source_url,
                    "source_tier": source_tier,
                    "content_type": document.get("content_type"),
                    "document_hash": document_hash,
                    "ingested_at": datetime.now(
                        timezone.utc
                    ).isoformat()
                }
            })

    return chunks
