# TradeVista AI

An Agentic AI-Powered Indian Stock Research Platform combining an **eight-agent research pipeline**, **five-agent LLM debate** (Gemini / OpenAI / Anthropic with deterministic rule-based fallback), a **dynamic hybrid RAG pipeline** (Tavily discovery, HTML/PDF ingestion, SQLite caching, FAISS + BM25 + RRF), **SQLite research history**, **Telegram alerts**, and an **interactive web dashboard with floating RAG chatbot**.

> **Disclaimer:** TradeVista AI performs research classification only. It does not place trades and is not financial advice.

---

## Architecture Overview

```text
dashboard.html (SPA + Research History + Floating RAG Chatbot)
        │
        ▼
app.py (Flask API + Background Orchestrator + 18:00 IST Scheduler)
  ├── Scout           → screen_stock_universe() over demo or live bundles
  ├── Technician      → scoring.py (SMA, EMA, RSI, MACD, RVOL, returns)
  ├── Fundamentalist  → scoring.py baseline + LLM structured fundamentals
  ├── Newsdesk        → Google News RSS sentiment + LLM developments summary
  ├── Bull            → Independent bullish thesis (LLM + RAG evidence)
  ├── Bear            → Independent bearish thesis (LLM + RAG evidence)
  ├── Judge           → Evaluates all agent outputs & issues BUY/WATCH/AVOID
  └── Messenger       → Telegram BUY alerts (deduplicated/day) + daily IST summary
        │
        ├── llm.py               (Gemini default, OpenAI, Anthropic, strict JSON validation)
        ├── data_sources.py      (yfinance historical OHLCV/valuation + Google News RSS)
        ├── scoring.py           (Deterministic fallback engine)
        ├── rag/
        │   ├── pipeline.py      (Thread-safe cache-first DynamicRAGPipeline)
        │   ├── source_discovery.py (Tavily web search + hostname tier scoring)
        │   ├── document_fetcher.py (SSRF-guarded HTML/PDF fetcher + date extraction)
        │   ├── cache_manager.py    (WAL SQLite metadata + JSON/PDF cache)
        │   ├── ingestion.py        (Chunking, section detection, SHA-256 IDs)
        │   ├── embeddings.py       (sentence-transformers/all-MiniLM-L6-v2)
        │   ├── retrieval.py        (FAISS + BM25Okapi + RRF + JSON corpus storage)
        │   └── generator.py        (Grounded LLM answer + verified citations)
        └── tradevista_ai.db     (SQLite WAL: runs, verdicts, telegram_alerts, summaries)
```

### API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Renders `dashboard.html` |
| `POST` | `/start` | Starts a `demo` or `live` background research run (`{"mode": "demo"\|"live"}`) |
| `GET` | `/status` | Current run state, KPIs, 8 agent statuses, and live verdicts |
| `GET` | `/config` | Brand, LLM provider, Telegram/Tavily status, threshold, and dynamic universe |
| `GET` | `/api/universe` | Configured stock universe from `universe.json` |
| `GET` | `/history` | Latest 50 persisted research runs |
| `GET` | `/history/<run_id>` | Full verdicts, agent analysis, and RAG citations for a run |
| `POST` | `/api/chat` | Dynamic RAG chatbot (`{"symbol": "INFY", "question": "..."}`) |
| `POST` | `/telegram/daily-summary` | Sends today's IST research summary via Telegram |

---

## Setup & Local Execution

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` with your credentials:
- Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` to enable the 5-agent LLM debate and chatbot answers (leave `LLM_PROVIDER=none` to run strictly in deterministic rule-based fallback mode).
- Optionally set `TAVILY_API_KEY` for live web document discovery (when omitted, cached/indexed RAG documents are still searched).
- Optionally set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for BUY alerts and the daily 18:00 IST summary.

### 3. Start the server

```bash
python3 app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Configuration Reference

See [.env.example](.env.example) for all supported variables:
- **App:** `BRAND`, `PORT`, `AGENT_DELAY`, `SCOUT_SHORTLIST`, `DEMO_SHORTLIST`, `LIVE_SHORTLIST`
- **LLM:** `LLM_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`
- **RAG:** `TAVILY_API_KEY`
- **Telegram:** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `CONFIDENCE_THRESHOLD`

Stock universe symbols and official domains are configured generically in `universe.json`.

---

## Testing

Run the isolated automated test suite (external APIs, LLMs, and embeddings are mocked):

```bash
pytest -v
```

You can also run the existing standalone mock LLM script directly:

```bash
python3 test_llm_mock.py
```