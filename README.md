# TradeVista AI

An Agentic AI-Powered Stock Research Platform combining an **eight-agent research pipeline**, **five-agent LLM debate** (Gemini / OpenAI / Anthropic with deterministic rule-based fallback), a **dynamic hybrid RAG pipeline** (Tavily discovery, HTML/PDF ingestion, SQLite caching, FAISS + BM25 + RRF), **SQLite research history**, **Telegram alerts**, and a **dark institutional fintech web terminal** with a **natural-language RAG chatbot**.

> **Disclaimer:** TradeVista AI performs research classification only. It does not place trades and is not financial advice.

---

## Tech Stack

- **Frontend:** Vanilla HTML5, CSS3, and JavaScript (no frameworks, no npm/build step), inline SVG icons, and Google Fonts (`Plus Jakarta Sans`, `Inter`, `JetBrains Mono`)
- **Backend:** Python 3.12, Flask, Flask-CORS
- **Database & Cache:** SQLite (WAL mode) for run history, verdicts, Telegram alerts, and RAG document cache metadata
- **AI & RAG:** Gemini (default), OpenAI, or Anthropic with deterministic fallback; `FAISS`, `BM25Okapi`, `sentence-transformers/all-MiniLM-L6-v2`, Reciprocal Rank Fusion (RRF), PyMuPDF, BeautifulSoup4, and Tavily web search
- **Market Data & Alerts:** `yfinance`, Google News RSS, Telegram Bot API

---

## Key Features

- **Dark Institutional Fintech UI (`dashboard.html` & `history.html`):** Obsidian terminal theme, sticky frosted topbar with scroll-spy navigation, executive command bar with run progress bar, KPI strip with `Top Pick` spark bar, 4×2 8-agent committee board, dense equity verdicts table, and expandable Research Dossiers (Bull vs Bear conviction balance bar, structured agent cards, and clickable RAG source citations).
- **Multi-Agent Research & Debate:** Scout screens the configured universe (`universe.json`); Technician, Fundamentalist, and Newsdesk establish rule-based baseline scores; Fundamentalist, Newsdesk, Bull, Bear, and Judge run evidence-grounded LLM debate with automatic fallback if no LLM key is set or an API call fails.
- **Recent 5 Runs + Dedicated History Archive:** The main dashboard displays only the **5 most recent runs** (`/history?limit=5`) and links to `/history/all` (`history.html`) for the full searchable and filterable run archive with expandable Research Dossiers.
- **Natural-Language AI Research Assistant:** Symbol-free floating dockable chatbot (`#chatSection` / `Ask AI` drawer) that understands company questions in plain English, resolves **any public company**, remembers verified context across follow-ups, asks for clarification when no company matches or is specified, supports toggling live web search via **Tavily**, and renders XSS-safe Markdown with inline clickable citations.
- **Alerts & Scheduling:** Deduplicated daily Telegram BUY alerts above `CONFIDENCE_THRESHOLD` and an automatic daily summary at **18:00 IST (`Asia/Kolkata`)**.

---

## Architecture Overview

```text
dashboard.html (Dark Terminal SPA + Recent 5 Runs + Floating NL Chatbot)
history.html   (Dedicated /history/all Searchable & Filterable Archive)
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
        │   ├── pipeline.py      (Thread-safe cache-first DynamicRAGPipeline & NL chat)
        │   ├── source_discovery.py (Tavily web search, company resolution & tier scoring)
        │   ├── document_fetcher.py (SSRF-guarded HTML/PDF fetcher + date extraction)
        │   ├── cache_manager.py    (WAL SQLite metadata + JSON/PDF cache)
        │   ├── ingestion.py        (Chunking, section detection, SHA-256 IDs)
        │   ├── embeddings.py       (sentence-transformers/all-MiniLM-L6-v2)
        │   ├── retrieval.py        (FAISS + BM25Okapi + RRF + JSON corpus storage)
        │   └── generator.py        (NL query understanding + grounded cited answers)
        └── tradevista_ai.db     (SQLite WAL: runs, verdicts, telegram_alerts, summaries)
```

### API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Renders `dashboard.html` |
| `GET` | `/history/all` | Renders `history.html` (full searchable/filterable run archive) |
| `POST` | `/start` | Starts a `demo` or `live` background research run (`{"mode": "demo"\|"live"}`) |
| `GET` | `/status` | Current run state, KPIs, 8 agent statuses, and live verdicts |
| `GET` | `/config` | Brand, LLM provider, Telegram/Tavily status, threshold, and dynamic universe |
| `GET` | `/api/universe` | Configured stock universe from `universe.json` |
| `GET` | `/history` | Recent research runs with `total_count` (supports `?limit=`, default `50`, max `200`; dashboard requests `?limit=5`) |
| `GET` | `/history/<run_id>` | Full verdicts, agent analysis, and RAG citations for a run |
| `POST` | `/api/chat` | Natural-language RAG chatbot (`{"question": "...", "last_company": "...", "history": [...], "force_live": true\|false}`; optional `company`/`symbol` also accepted) |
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
- Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` to enable the 5-agent LLM debate and LLM-backed chatbot answers (leave `LLM_PROVIDER=none` to run strictly in deterministic rule-based fallback mode).
- Optionally set `TAVILY_API_KEY` for live web document discovery and real-time chatbot company research (when omitted, cached/indexed RAG documents are still searched).
- Optionally set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for BUY alerts and the daily 18:00 IST summary.

### 3. Start the server

```bash
python3 app.py
```

Open **http://127.0.0.1:5000** in your browser (and **http://127.0.0.1:5000/history/all** for the full run archive).

---

## Configuration Reference

See [.env.example](.env.example) for all supported variables:
- **App:** `BRAND`, `PORT`, `AGENT_DELAY`, `SCOUT_SHORTLIST`, `DEMO_SHORTLIST`, `LIVE_SHORTLIST`
- **LLM:** `LLM_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`
- **RAG:** `TAVILY_API_KEY`
- **Telegram:** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `CONFIDENCE_THRESHOLD`

Stock universe symbols and official domains are configured generically in `universe.json` (the natural-language chatbot can research companies outside this list as well when Tavily is configured).

---

## Testing

Run the isolated automated test suite (configured in `pytest.ini` to run `tests/test_tradevista.py` with external APIs, LLMs, and embeddings mocked):

```bash
pytest -v
```

You can also run the existing standalone mock LLM script directly:

```bash
python3 test_llm_mock.py
```