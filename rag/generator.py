
import json
import os
import re

from llm import _call_llm
from rag.retrieval import HybridRetriever


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "whats", "what's",
    "which", "who", "how", "why", "when", "where", "tell", "me", "about",
    "give", "show", "explain", "analyze", "analyse", "compare", "summarize",
    "summarise", "overview", "company", "companies", "stock", "stocks",
    "share", "shares", "this", "that", "these", "those", "it", "its", "their",
    "they", "them", "latest", "recent", "current", "currently", "today",
    "news", "risk", "risks", "revenue", "profit", "profits", "earnings",
    "results", "financial", "financials", "performance", "growth", "strategy",
    "strategies", "debt", "valuation", "outlook", "future", "business",
    "segment", "segments", "report", "annual", "quarterly", "q1", "q2", "q3",
    "q4", "fy", "in", "on", "of", "for", "to", "from", "with", "and", "or",
    "doing", "performing", "going", "price", "market", "invest", "buy", "sell",
    "hold", "should", "i", "we", "you", "my", "our", "your", "please", "can",
    "could", "would", "hi", "hello", "hey", "thanks", "thank", "good",
    "morning", "evening", "afternoon", "help", "info", "information", "details",
    "update", "updates", "announcement", "announcements", "major", "key",
    "best", "top", "biggest", "main", "any", "some", "more", "like", "know",
    "want", "need", "find", "search", "look", "up", "check", "fetch", "get",
}

_FOLLOWUP_PRONOUNS = {
    "it", "its", "it's", "their", "them", "they", "this company", "that company",
    "this stock", "that stock", "the company", "the stock", "same company",
}

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|greetings|yo|sup|howdy|thanks|thank\s+you)[\s!.,?]*$",
    re.IGNORECASE,
)


def _deterministic_understand_query(question, last_company=None, universe=None):
    """Lightweight fallback extractor used when no LLM provider key is configured."""
    text = (question or "").strip()
    lower = text.lower()

    if not text or _GREETING_RE.match(text):
        return {
            "intent": "greeting",
            "company_name": None,
            "symbol_hint": None,
            "needs_clarification": True,
            "reply": (
                "Hello! I'm TradeVista AI. Ask me about any company in plain English — "
                "for example, \"What are the latest financials and risks for Infosys?\" or "
                "\"Tell me about Tata Motors EV growth.\""
            ),
        }

    # 1. Check known universe companies by full name or symbol.
    if universe:
        sorted_uni = sorted(
            universe,
            key=lambda c: len(c.get("name", "")),
            reverse=True,
        )
        for company in sorted_uni:
            name = (company.get("name") or "").strip()
            sym = (company.get("symbol") or "").strip()
            if name and re.search(rf"\b{re.escape(name.lower())}\b", lower):
                return {
                    "intent": "company_research",
                    "company_name": name,
                    "symbol_hint": sym,
                    "needs_clarification": False,
                    "reply": "",
                }
            if sym and len(sym) >= 2 and re.search(rf"\b{re.escape(sym.lower())}\b", lower):
                return {
                    "intent": "company_research",
                    "company_name": name or sym,
                    "symbol_hint": sym,
                    "needs_clarification": False,
                    "reply": "",
                }

    # 2. Check explicit natural-language patterns around a company name.
    patterns = [
        r"(?:tell\s+me\s+about|info(?:rmation)?\s+on|research|analy[sz]e|explain|overview\s+of|summary\s+of)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&.\- ]{1,40}?)(?:\s+(?:stock|share|shares|company|latest|recent|earnings|results|revenue|profit|risks?|debt|news|growth|strategy|outlook|valuation|performance|financials?|in|for|this|next|today|quarter|year|fy\d+)\b|[?.!,]|$)",
        r"(?:for|of|on|about|regarding)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9&.\- ]{1,40}?)(?:\s+(?:stock|share|shares|company|latest|recent|earnings|results|revenue|profit|risks?|debt|news|growth|strategy|outlook|valuation|performance|financials?|in|this|next|today|quarter|year|fy\d+)\b|[?.!,]|$)",
        r"\b([A-Za-z][A-Za-z0-9&.\- ]{1,35}?)'s\b",
        r"\bhow\s+is\s+([A-Za-z][A-Za-z0-9&.\- ]{1,35}?)\s+(?:doing|performing|looking|valued)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        candidate = match.group(1).strip(" .,?!;:")
        words = [w for w in re.split(r"\s+", candidate) if w]
        # Strip leading/trailing stopwords cleanly
        while words and words[0].lower() in _STOPWORDS:
            words.pop(0)
        while words and words[-1].lower() in _STOPWORDS:
            words.pop()
        if not words:
            continue
        cleaned = " ".join(words)
        if cleaned.lower() in _STOPWORDS or cleaned.lower() in _FOLLOWUP_PRONOUNS:
            continue
        if len(cleaned) >= 2:
            return {
                "intent": "company_research",
                "company_name": cleaned,
                "symbol_hint": None,
                "needs_clarification": False,
                "reply": "",
            }

    # 3. Check if user typed a bare company name or ticker (1–3 tokens, not all stopwords).
    raw_words = re.findall(r"[A-Za-z0-9&.\-]+", text)
    if 1 <= len(raw_words) <= 3 and any(w.lower() not in _STOPWORDS for w in raw_words):
        non_stop = [w for w in raw_words if w.lower() not in _STOPWORDS]
        if non_stop and all(len(w) >= 2 for w in non_stop):
            candidate = " ".join(non_stop)
            if candidate.lower() not in _FOLLOWUP_PRONOUNS:
                return {
                    "intent": "company_research",
                    "company_name": candidate,
                    "symbol_hint": None,
                    "needs_clarification": False,
                    "reply": "",
                }

    # 4. Resolve follow-up pronouns against last discussed company.
    if last_company and (
        any(re.search(rf"\b{re.escape(p)}\b", lower) for p in _FOLLOWUP_PRONOUNS)
        or (len(raw_words) <= 8 and any(w.lower() in {"risk", "risks", "debt", "revenue", "profit", "earnings", "outlook", "valuation", "growth", "news", "dividend", "margins", "margin", "strategy", "competitors"} for w in raw_words))
    ):
        return {
            "intent": "company_research",
            "company_name": last_company,
            "symbol_hint": None,
            "needs_clarification": False,
            "reply": "",
        }

    # 5. Ambiguous — ask which company the user means.
    return {
        "intent": "clarify_company",
        "company_name": None,
        "symbol_hint": None,
        "needs_clarification": True,
        "reply": (
            "Which company would you like me to research? You can ask naturally — for example, "
            "\"What are Infosys's latest quarterly results?\" or \"Tell me about NVIDIA's growth risks.\""
        ),
    }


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

    def _llm_configured(self):
        provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
        if provider == "gemini":
            return bool((os.getenv("GEMINI_API_KEY") or "").strip())
        if provider == "openai":
            return bool((os.getenv("OPENAI_API_KEY") or "").strip())
        if provider == "anthropic":
            return bool((os.getenv("ANTHROPIC_API_KEY") or "").strip())
        return False

    def understand_query(self, question, history=None, last_company=None, universe=None):
        """
        Understand a natural-language user question and extract the target company.
        Uses the configured LLM when available, falling back cleanly to deterministic parsing.
        """
        text = (question or "").strip()
        if not text:
            return {
                "intent": "clarify_company",
                "company_name": None,
                "symbol_hint": None,
                "needs_clarification": True,
                "reply": "Please type your question and mention the company you'd like to research.",
            }

        if not self._llm_configured():
            return _deterministic_understand_query(text, last_company=last_company, universe=universe)

        recent_turns = []
        if isinstance(history, list):
            for msg in history[-6:]:
                if isinstance(msg, dict) and msg.get("role") in ("user", "assistant"):
                    recent_turns.append(
                        f"{msg['role'].upper()}: {str(msg.get('content', ''))[:300]}"
                    )
        history_block = "\n".join(recent_turns) if recent_turns else "None"
        known_list = ", ".join(
            f"{c.get('name')} ({c.get('symbol')})"
            for c in (universe or [])[:20]
            if isinstance(c, dict)
        ) or "None"

        prompt = f"""
You are TradeVista AI, an equity research chatbot.
Analyze the user's natural-language message and identify which company they want to research.

RECENT CONVERSATION:
{history_block}

LAST DISCUSSED COMPANY: {last_company or "None"}
KNOWN TRACKED COMPANIES (examples only — the user can ask about ANY real company globally): {known_list}

USER MESSAGE:
{text}

Return valid JSON only:
{{
    "intent": "company_research" | "greeting" | "general_finance" | "clarify_company",
    "company_name": "Official or user-stated company name, or null if none",
    "symbol_hint": "Stock ticker if obvious (e.g. INFY, AAPL, NVDA), or null",
    "needs_clarification": false,
    "reply": "Short helpful reply ONLY when intent is greeting, general_finance, or clarify_company; otherwise empty string"
}}

Rules:
- If the user asks about a specific company (even a fictional or misspelled name), set intent="company_research", put that exact name in company_name, and needs_clarification=false so our web search can verify whether it exists.
- If the user uses pronouns like "it", "its", "their", "this stock", or asks a short follow-up like "What about debt?" AND LAST DISCUSSED COMPANY is not None, resolve company_name to LAST DISCUSSED COMPANY.
- If the user asks a company-specific question (e.g. "What are the risks?") with NO company mentioned and NO LAST DISCUSSED COMPANY, set intent="clarify_company", company_name=null, needs_clarification=true, and politely ask which company they mean.
- If the user sends a greeting (e.g. "hi"), set intent="greeting", needs_clarification=true, and reply warmly offering to research any company.
- If the user asks a general finance concept question (e.g. "What is P/E ratio?"), set intent="general_finance", needs_clarification=false, and give a concise educational answer in reply (mentioning they can also ask about any specific company).
- Never invent a company when the user didn't mention one.
"""
        try:
            provider = self._select_provider()
            parsed = _call_llm(provider, prompt)
            if not isinstance(parsed, dict):
                raise ValueError("Invalid query-understanding JSON.")
            intent = str(parsed.get("intent") or "clarify_company").strip().lower()
            if intent not in {"company_research", "greeting", "general_finance", "clarify_company"}:
                intent = "clarify_company"
            company_name = parsed.get("company_name")
            if isinstance(company_name, str):
                company_name = company_name.strip() or None
            else:
                company_name = None
            symbol_hint = parsed.get("symbol_hint")
            if isinstance(symbol_hint, str):
                symbol_hint = symbol_hint.strip().upper() or None
            else:
                symbol_hint = None
            reply = parsed.get("reply")
            reply = reply.strip()[:800] if isinstance(reply, str) else ""
            needs_clarification = bool(parsed.get("needs_clarification", False))
            if intent == "company_research" and not company_name:
                intent = "clarify_company"
                needs_clarification = True
                if not reply:
                    reply = "Which company would you like me to research? Please include the company name or ticker symbol."
            return {
                "intent": intent,
                "company_name": company_name,
                "symbol_hint": symbol_hint,
                "needs_clarification": needs_clarification,
                "reply": reply,
            }
        except Exception:
            return _deterministic_understand_query(text, last_company=last_company, universe=universe)

    def build_prompt(self, question, retrieved_chunks, company_name=None):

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
        company_line = f"\nTARGET COMPANY: {company_name}\n" if company_name else ""

        return f"""
You are TradeVista, an AI-powered financial research assistant.

Answer the user's question using ONLY the supplied document evidence.
{company_line}
USER QUESTION:
{question}

RETRIEVED DOCUMENT EVIDENCE:
{context}

INSTRUCTIONS:
1. Answer clearly and directly using concise Markdown formatting (headings/bullets where helpful).
2. Do not invent facts, figures or financial information.
3. Use the correct fiscal year and units.
4. If the supplied sources do NOT actually refer to the requested company (or no such real company can be verified from the evidence), set "company_not_found": true and politely ask the user to double-check the spelling or clarify which company they mean.
5. If evidence is insufficient for the specific question, explicitly say so.
6. Do not confuse standalone and consolidated figures.
7. Include source citations inline using bracketed source numbers like [1], [2].
8. Prioritize official company/regulatory sources (tier 3) over third-party commentary.
9. Distinguish facts from interpretation and note publication dates when relevant.
10. Do not provide personalized investment recommendations.
11. Cite only source numbers that appear in the supplied evidence.
12. Do not invent page numbers, URLs, document names or sections.
13. Cite HTML sources using their source number; page numbers
    are only applicable when the evidence provides a PDF page.

Return valid JSON in this format:

{{
    "answer": "Your detailed answer here.",
    "citations": [
        {{
            "source_number": 1
        }}
    ],
    "insufficient_evidence": false,
    "company_not_found": false
}}
"""

    def ask(self, question, symbol=None, top_k=5, retrieved_chunks=None, company_name=None):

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
                "insufficient_evidence": True,
                "company_not_found": False,
            }

        prompt = self.build_prompt(
            question,
            retrieved_chunks,
            company_name=company_name,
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
        response["company_not_found"] = bool(response.get("company_not_found", False))

        return response

