import json
import os
import pickle
import sqlite3
import sys
import threading
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure sentence_transformers stub exists if heavy PyTorch stack is not installed.
if "sentence_transformers" not in sys.modules:
    st_mod = types.ModuleType("sentence_transformers")

    class _DummyST:
        def __init__(self, *args, **kwargs):
            pass

    st_mod.SentenceTransformer = _DummyST
    sys.modules["sentence_transformers"] = st_mod

import data_sources
import llm
import scoring
from rag.cache_manager import DocumentCache
from rag.document_fetcher import DocumentFetcher
from rag.generator import RAGGenerator
from rag.ingestion import ingest_fetched_document
from rag.pipeline import DynamicRAGPipeline
from rag.retrieval import HybridRetriever
from rag.source_discovery import SourceDiscovery


class FakeEmbeddingModel:
    """Deterministic lightweight embedding model producing normalized 8-dim vectors."""

    def __init__(self, dim=8):
        self.dim = dim
        self.query_calls = 0

    def _embed_text(self, text):
        vec = np.zeros(self.dim, dtype="float32")
        lower = text.lower()
        for token in lower.split():
            vec[hash(token) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def encode_documents(self, texts):
        if not texts:
            return np.empty((0, self.dim), dtype="float32")
        return np.vstack([self._embed_text(t) for t in texts]).astype("float32")

    def encode_query(self, query):
        self.query_calls += 1
        return self._embed_text(query).reshape(1, -1).astype("float32")


@pytest.fixture
def temp_app(tmp_path, monkeypatch):
    """Import app with an isolated temporary SQLite DB path."""
    import app as tv_app

    db_file = tmp_path / "test_tradevista.db"
    monkeypatch.setattr(tv_app, "DB_PATH", db_file)
    tv_app.init_db()
    with tv_app.state_lock:
        tv_app.state["running"] = False
        tv_app.state["phase"] = "idle"
        tv_app.state["verdicts"] = []
        tv_app.state["error"] = None
    yield tv_app


def _sample_evidence(symbol="INFY", name="Infosys"):
    return {
        "symbol": symbol,
        "name": name,
        "cap_segment": "large-cap",
        "sector": "IT",
        "price": {
            "live": 1500.0,
            "day_open": 1480.0,
            "day_high": 1520.0,
            "day_low": 1475.0,
            "prev_close": 1485.0,
            "day_change_pct": 1.01,
            "volume": 950000,
        },
        "range_52w": {"high": 1600.0, "low": 1200.0, "position_pct": 75.0},
        "technicals": {
            "sma": 1456.3,
            "price_vs_sma_pct": 3.0,
            "ema": 1480.0,
            "rsi": 62.0,
            "macd": 12.5,
            "macd_signal": 9.2,
            "rvol": 1.8,
            "window_return_pct": 4.5,
            "trend": "up",
        },
        "analyst": {
            "consensus": "buy",
            "num_analysts": 25,
            "buy_pct": 84,
            "target_mean": 1620.0,
            "upside_pct": 8.0,
            "valuation": {"debt_to_equity": 20.0, "forward_pe": 22.0},
        },
        "news": {
            "headline_count": 3,
            "total": 3,
            "positive": 2,
            "negative": 1,
            "neutral": 0,
            "weighted_sentiment": 0.4,
        },
        "data_gaps": [],
    }


def _mock_llm_responses():
    return [
        {
            "summary": "Solid operating margin profile.",
            "strengths": ["Recurring digital demand [R1]"],
            "risks": ["Client budget caution [R1]"],
            "growth_opportunities": ["AI transformation deals [R1]"],
            "data_gaps": [],
        },
        {
            "summary": "Recent updates are net constructive.",
            "positive_developments": ["New multi-year deal [R1]"],
            "negative_developments": [],
            "potential_impact": "Supports revenue visibility.",
            "data_gaps": [],
        },
        {"score": 82, "reasons": ["Strong demand [R1]", "Healthy analyst upside"]},
        {"score": 30, "reasons": ["Macro spending risk [R1]"]},
        {
            "verdict": "BUY",
            "confidence": 8,
            "rationale": "Strong fundamentals and bullish momentum outweigh near-term risk [R1].",
            "key_catalyst": "AI services adoption",
        },
    ]


# ---------------------------------------------------------------------------
# Phase 1: Imports, Fetcher, Scoring, Symbols, Timezone
# ---------------------------------------------------------------------------

def test_document_fetcher_extracts_meta_and_jsonld_dates():
    fetcher = DocumentFetcher()
    from bs4 import BeautifulSoup

    soup_meta = BeautifulSoup(
        '<html><head><meta property="article:published_time" content="2026-01-15T09:00:00Z"></head></html>',
        "html.parser",
    )
    assert fetcher._extract_publication_date(soup_meta) == "2026-01-15T09:00:00Z"

    soup_jsonld = BeautifulSoup(
        '<html><head><script type="application/ld+json">{"@graph":[{"datePublished":"2026-02-01"}]}</script></head></html>',
        "html.parser",
    )
    assert fetcher._extract_publication_date(soup_jsonld) == "2026-02-01"
    assert fetcher._extract_publication_date(None) is None


def test_scoring_finite_number_validation_and_de_unit():
    assert scoring._number(float("nan")) is None
    assert scoring._number(float("inf")) is None
    assert scoring._number(float("-inf")) is None
    assert scoring._number(True) is None
    assert scoring._number("12.5") == 12.5

    result = scoring.evaluate(_sample_evidence())
    fund_reasons = " ".join(result["scores"]["Fundamentalist"]["reasons"])
    assert "20.0%" in fund_reasons
    assert 0 <= result["scores"]["Bull"]["score"] <= 100
    assert 0 <= result["scores"]["Bear"]["score"] <= 100
    assert result["verdict"]["verdict"] in {"BUY", "WATCH", "AVOID"}


def test_fetch_analyst_data_preserves_valuation_without_targets():
    mock_stock = MagicMock()
    mock_stock.get_info.return_value = {
        "trailingPE": 18.5,
        "priceToBook": 3.2,
        "returnOnEquity": 0.21,
    }
    data = data_sources.fetch_analyst_data(mock_stock, 1000.0)
    assert data is not None
    assert data["consensus"] is None
    assert data["valuation"]["trailing_pe"] == 18.5


def test_normalize_symbol_and_ist_timezone(temp_app):
    assert temp_app.normalize_symbol("INFY.NS") == "INFY"
    assert temp_app.normalize_symbol(" reliance.bo ") == "RELIANCE"
    assert temp_app.normalize_symbol("TCS") == "TCS"
    ts = temp_app.now_ist()
    assert ts.endswith("+05:30")


# ---------------------------------------------------------------------------
# Phase 2: LLM Debate, RAG, Cache, Thread Safety, Citations
# ---------------------------------------------------------------------------

def test_llm_debate_preserves_scores_and_passes_fund_news_to_debate():
    ev = _sample_evidence()
    baseline = scoring.evaluate(ev)
    baseline_fund_score = baseline["scores"]["Fundamentalist"]["score"]
    baseline_news_score = baseline["scores"]["Newsdesk"]["score"]

    rag_evidence = {
        "symbol": "INFY",
        "company": "Infosys",
        "chunks": [
            {
                "text": "Digital transformation revenue grew strongly.",
                "metadata": {
                    "symbol": "INFY",
                    "company": "Infosys",
                    "document_name": "Annual Report FY25",
                    "section": "financial_performance",
                    "publication_date": "2025-05-01",
                    "source_url": "https://www.infosys.com/report.pdf",
                    "source_tier": 3,
                    "page": 12,
                },
            }
        ],
    }

    with patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}):
        with patch("llm._call_gemini", side_effect=_mock_llm_responses()) as mocked:
            result = llm.analyze_debate(ev, baseline, rag_evidence=rag_evidence)

    assert mocked.call_count == 5
    assert result is not None

    # Rule-based scores preserved alongside LLM summaries
    fund = result["scores"]["Fundamentalist"]
    news = result["scores"]["Newsdesk"]
    assert fund["score"] == baseline_fund_score
    assert fund["llm_used"] is True
    assert fund["summary"] == "Solid operating margin profile."
    assert len(fund["reasons"]) > 0

    assert news["score"] == baseline_news_score
    assert news["llm_used"] is True
    assert news["summary"] == "Recent updates are net constructive."

    # Verify Fundamentalist & Newsdesk findings reached Bull, Bear, and Judge prompts
    bull_prompt, bear_prompt, judge_prompt = (
        mocked.call_args_list[2].args[0],
        mocked.call_args_list[3].args[0],
        mocked.call_args_list[4].args[0],
    )
    for prompt in (bull_prompt, bear_prompt, judge_prompt):
        assert "Solid operating margin profile." in prompt
        assert "New multi-year deal [R1]" in prompt

    # Verify exact R1 citation metadata exposed
    assert len(result["rag_sources"]) == 1
    assert result["rag_sources"][0]["source_id"] == "R1"
    assert result["rag_sources"][0]["source_tier"] == 3


def test_llm_debate_falls_back_on_validation_error():
    ev = _sample_evidence()
    baseline = scoring.evaluate(ev)
    bad_responses = _mock_llm_responses()
    # BUY verdict conflicts with Bull <= Bear
    bad_responses[2]["score"] = 25
    bad_responses[3]["score"] = 70

    with patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}):
        with patch("llm._call_gemini", side_effect=bad_responses):
            result = llm.analyze_debate(ev, baseline)
    assert result is None


def test_call_gemini_uses_header_not_query_param():
    fake_resp = MagicMock()
    fake_resp.ok = True
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]
    }
    with patch.dict(os.environ, {"GEMINI_API_KEY": "secret-test-key"}):
        with patch("llm.requests.post", return_value=fake_resp) as post:
            data = llm._call_gemini("test prompt")

    assert data == {"ok": True}
    kwargs = post.call_args.kwargs
    assert "params" not in kwargs or "key" not in (kwargs.get("params") or {})
    assert kwargs["headers"]["x-goog-api-key"] == "secret-test-key"


def test_source_discovery_works_without_tavily_key():
    with patch.dict(os.environ, {"TAVILY_API_KEY": ""}, clear=False):
        discovery = SourceDiscovery()
        assert discovery.is_configured() is False
        company = discovery.get_company("INFY.NS")
        assert company["symbol"] == "INFY"
        with pytest.raises(RuntimeError, match="TAVILY_API_KEY"):
            discovery.search_web("Infosys earnings")


def test_hybrid_retriever_filters_before_candidate_k_and_uses_json_bm25(tmp_path, monkeypatch):
    import rag.retrieval as ret_mod

    monkeypatch.setattr(ret_mod, "INDEX_DIR", tmp_path)
    embed = FakeEmbeddingModel(dim=8)
    retriever = HybridRetriever(embedding_model=embed)

    chunks = []
    # Add 20 chunks for TCS so it dominates global results
    for i in range(20):
        chunks.append({
            "chunk_id": f"tcs_{i}",
            "text": f"TCS revenue growth digital services profit {i}",
            "metadata": {
                "symbol": "TCS",
                "company": "Tata Consultancy Services",
                "document_name": f"TCS Doc {i}",
                "section": "financial_performance",
                "source_tier": 3,
                "publication_date": "2026-01-10",
            },
        })
    # Add 2 chunks for INFY + 1 excluded tier 0 chunk
    chunks.append({
        "chunk_id": "infy_1",
        "text": "Infosys business risk cybersecurity regulatory",
        "metadata": {
            "symbol": "INFY",
            "company": "Infosys",
            "document_name": "INFY Official Filing",
            "section": "risk_management",
            "source_tier": 3,
            "publication_date": "2026-02-15",
        },
    })
    chunks.append({
        "chunk_id": "infy_tier0",
        "text": "Infosys untrusted excluded snippet",
        "metadata": {
            "symbol": "INFY",
            "company": "Infosys",
            "source_tier": 0,
        },
    })

    retriever.build_index(chunks)
    retriever.save_index("unit_test")
    assert (tmp_path / "unit_test_bm25.json").exists()
    assert not (tmp_path / "unit_test_bm25.pkl").exists()

    # Reload via JSON
    reloaded = HybridRetriever(embedding_model=FakeEmbeddingModel(dim=8))
    reloaded.load_index("unit_test")
    # Even with tiny candidate_k=2, INFY must not be starved out by 20 TCS chunks
    results = reloaded.search(
        query="business risk cybersecurity",
        top_k=5,
        symbol="INFY.NS",
        candidate_k=2,
    )
    assert len(results) == 1
    assert results[0]["chunk_id"] == "infy_1"

    # Also verify legacy pickle index loads cleanly
    (tmp_path / "unit_test_bm25.json").unlink()
    with open(tmp_path / "unit_test_bm25.pkl", "wb") as f:
        pickle.dump(retriever.tokenized_corpus, f)
    legacy = HybridRetriever(embedding_model=FakeEmbeddingModel(dim=8))
    legacy.load_index("unit_test")
    assert len(legacy.documents) == len(chunks)


def test_rag_pipeline_cache_only_avoids_double_retrieval(tmp_path, monkeypatch):
    import rag.pipeline as pipe_mod
    import rag.retrieval as ret_mod

    monkeypatch.setattr(pipe_mod, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(ret_mod, "INDEX_DIR", tmp_path)

    with patch.dict(os.environ, {"TAVILY_API_KEY": "", "LLM_PROVIDER": "openai"}, clear=False):
        with patch.object(pipe_mod, "HybridRetriever") as MockRet:
            embed = FakeEmbeddingModel(dim=8)
            real_ret = HybridRetriever(embedding_model=embed)
            real_ret.build_index([
                {
                    "chunk_id": f"infy_{i}",
                    "text": f"Infosys annual report risk factor {i}",
                    "metadata": {
                        "symbol": "INFY",
                        "company": "Infosys",
                        "document_name": "INFY AR",
                        "section": "risk_management",
                        "source_url": "https://www.infosys.com/ar.pdf",
                        "source_tier": 3,
                        "page": i + 1,
                    },
                }
                for i in range(5)
            ])
            MockRet.return_value = real_ret

            pipeline = DynamicRAGPipeline()

            with patch("rag.generator._call_llm", return_value={
                "answer": "Key risks include cybersecurity [1].",
                "citations": [{"source_number": 1}, {"source_number": True}],
                "insufficient_evidence": False,
            }):
                res = pipeline.ask("INFY.NS", "What are the major business risks?", top_k=5)

    assert res["retrieval_mode"] == "cache"
    assert embed.query_calls == 1  # No redundant double query encoding!
    assert len(res["citations"]) == 1
    assert res["citations"][0]["source_number"] == 1
    assert res["citations"][0]["source_credibility"] == "Official"

    # Thread safety smoke test
    errors = []

    def worker():
        try:
            pipeline.retrieve_evidence("INFY", "risks", top_k=3)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_document_cache_wal_hash_and_pdf_cleanup(tmp_path, monkeypatch):
    import rag.cache_manager as cm

    monkeypatch.setattr(cm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(cm, "DATABASE_PATH", tmp_path / "document_cache.db")
    cache = DocumentCache()

    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake")
    doc = {
        "title": "Sample PDF",
        "source_url": "https://example.com/doc.pdf",
        "content_type": "pdf",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "publication_date": "2026-01-10",
        "text": "Quarterly revenue increased.",
        "local_path": str(pdf_file),
    }
    cache.save(doc)
    items = cache.list_cached_documents()
    assert len(items) == 1
    assert items[0]["publication_date"] == "2026-01-10"

    cache.delete(doc["source_url"])
    assert not pdf_file.exists()
    assert cache.get(doc["source_url"]) is None


# ---------------------------------------------------------------------------
# Phase 3 & 4: Flask End-to-End, Loop Persistence, History, Telegram, UI
# ---------------------------------------------------------------------------

def test_flask_demo_run_persists_all_shortlisted_stocks_and_history(temp_app):
    client = temp_app.app.test_client()

    # Check config & dynamic universe endpoints
    cfg = client.get("/config").get_json()
    assert cfg["agent_count"] == 8
    assert isinstance(cfg["universe"], list) and len(cfg["universe"]) >= 1
    assert "telegram_configured" in cfg
    assert "confidence_threshold" in cfg

    uni = client.get("/api/universe").get_json()
    assert len(uni["symbols"]) == len(cfg["universe"])

    # Run synchronously via run_agents with LLM disabled (deterministic fallback)
    with patch.dict(os.environ, {"LLM_PROVIDER": "none", "AGENT_DELAY": "0"}):
        with patch.object(temp_app, "rag_pipeline", None):
            with patch("app.DynamicRAGPipeline") as MockPipe:
                MockPipe.return_value.retrieve_evidence.return_value = {
                    "symbol": "INFY",
                    "company": "Infosys",
                    "chunks": [
                        {
                            "text": "Official revenue update.",
                            "metadata": {
                                "symbol": "INFY",
                                "company": "Infosys",
                                "document_name": "FY25 Report",
                                "section": "financial_performance",
                                "source_url": "https://www.infosys.com/fy25.pdf",
                                "source_tier": 3,
                                "page": 4,
                            },
                        }
                    ],
                    "retrieval_mode": "cache",
                    "sources_processed": 0,
                    "errors": [],
                    "insufficient_evidence": False,
                }
                res = client.post("/start", json={"mode": "demo"})
                assert res.status_code == 202
                run_id = res.get_json()["run_id"]

                # Wait for background thread to complete
                deadline = time.time() + 10
                while time.time() < deadline:
                    st = client.get("/status").get_json()
                    if not st["running"] and st["phase"] in ("completed", "error"):
                        break
                    time.sleep(0.05)

    assert st["phase"] == "completed"
    # Verify BOTH demo stocks (INFY + RELIANCE) were saved (fixes loop indentation bug!)
    hist = client.get("/history").get_json()["history"]
    row = next(r for r in hist if r["id"] == run_id)
    assert row["status"] == "completed"
    assert row["verdict_count"] == 2

    detail = client.get(f"/history/{run_id}").get_json()
    assert len(detail["verdicts"]) == 2
    assert all(v["name"] for v in detail["verdicts"])
    assert len(detail["verdicts"][0]["rag_sources"]) == 1

    # Verify Fundamentalist & Newsdesk stats match UI AGENTS keys
    assert "Covered" in st["agents"]["fundamentalist"]["stats"]
    assert "Avg upside" in st["agents"]["fundamentalist"]["stats"]
    assert "Headlines" in st["agents"]["newsdesk"]["stats"]
    assert "Net tone" in st["agents"]["newsdesk"]["stats"]


def test_live_evidence_normalizes_ns_suffix(temp_app):
    fake_market = {
        "symbol": "INFY.NS",
        "price": {"live": 1500.0},
        "technicals": {"trend": "up"},
        "range_52w": {},
        "analyst": None,
        "data_gaps": [],
    }
    fake_news = {
        "articles": [],
        "headline_count": 0,
        "positive": 0,
        "negative": 0,
        "neutral": 0,
    }
    with patch.dict(os.environ, {"LIVE_SHORTLIST": "1"}):
        with patch("app.fetch_stock_data", return_value=fake_market):
            with patch("app.fetch_company_news", return_value=fake_news):
                bundles = temp_app.load_live_evidence()

    assert len(bundles) == 1
    assert bundles[0]["symbol"] == "INFY"
    assert bundles[0]["ticker"] == "INFY.NS"


def test_telegram_alert_html_escaping_and_deduplication(temp_app):
    fake_resp = MagicMock()
    fake_resp.json.return_value = {"ok": True}
    fake_resp.raise_for_status.return_value = None

    verdict_payload = {
        "symbol": "INFY.NS",
        "name": "Infosys <Ltd>",
        "verdict": "BUY",
        "confidence": 8,
        "price": {"live": 1500.0},
        "rationale": "Bullish case_1 & growth [R1]",
        "key_catalyst": "AI *expansion*",
    }

    with patch.dict(os.environ, {
        "TELEGRAM_BOT_TOKEN": "tok",
        "TELEGRAM_CHAT_ID": "123",
        "CONFIDENCE_THRESHOLD": "7",
    }):
        with patch("app.requests.post", return_value=fake_resp) as post:
            first = temp_app.send_telegram_alert(verdict_payload, "live", 1)
            second = temp_app.send_telegram_alert(verdict_payload, "live", 2)

    assert first["status"] == "sent"
    assert second["status"] == "duplicate"
    sent_json = post.call_args.kwargs["json"]
    assert sent_json["parse_mode"] == "HTML"
    assert "&lt;Ltd&gt;" in sent_json["text"]
    assert "&amp; growth" in sent_json["text"]


def test_dashboard_html_contains_phase3_features(temp_app):
    client = temp_app.app.test_client()
    res = client.get("/")
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert "historySection" in body
    assert 'href="/history/all"' in body
    assert "/history?limit=5" in body
    assert "chatFab" in body
    assert "telegramBadge" in body
    assert "thresholdBadge" in body
    assert "renderSafeMarkdown" in body
    # Pure natural-language chatbot: no symbol/company selector box
    assert 'id="chatCompany"' not in body
    assert "chatContextChip" in body
    assert "chatLiveToggle" in body
    assert '<option value="RELIANCE" selected>' not in body
    assert "setInterval(pollStatus, 500)" not in body


def test_history_limit_and_dedicated_all_page(temp_app):
    with temp_app.get_db_connection() as conn:
        for i in range(7):
            conn.execute(
                "INSERT INTO runs (started_at, finished_at, mode, engine, status) VALUES (?, ?, ?, ?, ?)",
                (f"2026-12-3{i}T10:00:00+05:30", f"2026-12-3{i}T10:01:00+05:30", "demo", "rule-based scoring", "completed"),
            )
        conn.commit()

    client = temp_app.app.test_client()
    recent = client.get("/history?limit=5").get_json()
    assert len(recent["history"]) == 5
    assert recent["total_count"] == 7
    assert recent["history"][0]["id"] > recent["history"][-1]["id"]

    full = client.get("/history?limit=200").get_json()
    assert len(full["history"]) == 7
    assert full["total_count"] == 7

    page = client.get("/history/all")
    assert page.status_code == 200
    html_body = page.get_data(as_text=True)
    assert "Past Research Runs" in html_body
    assert 'href="/"' in html_body
    assert "/history?limit=200" in html_body


def test_source_discovery_resolves_any_company_and_tiers_correctly():
    with patch.dict(os.environ, {"TAVILY_API_KEY": ""}, clear=False):
        discovery = SourceDiscovery()

        # Known company resolved by name
        infy = discovery.resolve_company("Infosys")
        assert infy["symbol"] == "INFY"
        assert discovery.get_source_tier("https://www.infosys.com/news", "Infosys") == 3

        # Arbitrary custom company not in universe.json
        nvda = discovery.resolve_company("NVIDIA")
        assert nvda["symbol"] == "NVIDIA"
        assert nvda["name"] == "NVIDIA"
        assert nvda.get("is_custom") is True

        # Custom company regulatory domain is Tier 3, general web site is Tier 1 (not Tier 0!)
        assert discovery.get_source_tier("https://www.sec.gov/edgar/nvda", "NVIDIA") == 3
        assert discovery.get_source_tier("https://www.reuters.com/tech/nvidia", "NVIDIA") == 1
        assert discovery.get_source_tier("https://www.google.com/search?q=nvidia", "NVIDIA") == 0

        queries = discovery.build_queries(nvda["symbol"], "latest earnings", company=nvda)
        assert any("NVIDIA latest earnings" in q for q in queries)


def test_rag_pipeline_custom_company_live_tavily_and_snippet_fallback(tmp_path, monkeypatch):
    import rag.pipeline as pipe_mod
    import rag.retrieval as ret_mod

    monkeypatch.setattr(pipe_mod, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(ret_mod, "INDEX_DIR", tmp_path)

    with patch.dict(os.environ, {"TAVILY_API_KEY": "fake-tavily-key", "LLM_PROVIDER": "openai"}, clear=False):
        with patch.object(pipe_mod, "HybridRetriever") as MockRet:
            embed = FakeEmbeddingModel(dim=8)
            real_ret = HybridRetriever(embedding_model=embed)
            MockRet.return_value = real_ret

            pipeline = DynamicRAGPipeline(max_sources=2)

            fake_tavily_sources = [
                {
                    "company": "Tata Motors",
                    "symbol": "TATAMOTORS",
                    "sector": "General",
                    "title": "Tata Motors Q3 EV Sales Update",
                    "url": "https://example.com/tata-motors-ev",
                    "snippet": (
                        "Tata Motors reported strong electric vehicle revenue growth in Q3 "
                        "driven by higher passenger EV deliveries and expanding charging partnerships."
                    ),
                    "relevance_score": 0.92,
                    "published_date": "2026-12-20",
                    "source_tier": 1,
                    "query": "Tata Motors latest EV growth",
                }
            ]

            with patch.object(pipeline.discovery, "discover", return_value=fake_tavily_sources) as mock_disc:
                # Simulate target website blocking scraper (403) so snippet fallback triggers.
                with patch.object(pipeline.fetcher, "fetch", side_effect=RuntimeError("403 Forbidden")):
                    with patch("rag.generator._call_llm", return_value={
                        "answer": "Tata Motors showed strong EV revenue growth in Q3 [1].",
                        "citations": [{"source_number": 1}],
                        "insufficient_evidence": False,
                    }):
                        res = pipeline.ask(
                            symbol="Tata Motors",
                            question="EV growth",
                            top_k=5,
                            force_live=True,
                        )

    assert mock_disc.call_count == 1
    assert res["symbol"] == "TATAMOTORS"
    assert res["company"] == "Tata Motors"
    assert res["retrieval_mode"] == "live_web"
    assert res["sources_processed"] == 1
    assert len(res["citations"]) == 1
    assert res["citations"][0]["document"] == "Tata Motors Q3 EV Sales Update"
    assert res["citations"][0]["source_url"] == "https://example.com/tata-motors-ev"


def test_api_chat_accepts_arbitrary_company_and_force_live(temp_app):
    client = temp_app.app.test_client()
    fake_result = {
        "symbol": "APPLE",
        "company": "Apple",
        "answer": "Apple services revenue reached a record high [1].",
        "citations": [{"source_number": 1, "document": "Apple Newsroom", "source_url": "https://www.apple.com/newsroom"}],
        "retrieval_mode": "live_web",
        "sources_processed": 1,
        "errors": [],
        "insufficient_evidence": False,
    }
    with patch.object(temp_app, "rag_pipeline", None):
        with patch("app.DynamicRAGPipeline") as MockPipe:
            MockPipe.return_value.ask.return_value = fake_result
            res = client.post(
                "/api/chat",
                json={"company": "Apple", "question": "latest services revenue", "force_live": True},
            )

    assert res.status_code == 200
    payload = res.get_json()
    assert payload["ok"] is True
    assert payload["company"] == "Apple"
    assert payload["symbol"] == "APPLE"
    assert payload["sources_processed"] == 1
    assert payload["retrieval_mode"] == "live_web"
    MockPipe.return_value.ask.assert_called_once_with(
        symbol="Apple",
        question="latest services revenue",
        top_k=5,
        force_live=True,
    )


def test_deterministic_understand_query_variants():
    from rag.generator import _deterministic_understand_query

    universe = [
        {"symbol": "INFY", "name": "Infosys"},
        {"symbol": "RELIANCE", "name": "Reliance Industries"},
    ]

    r1 = _deterministic_understand_query("What are the latest financials for Infosys?", universe=universe)
    assert r1["intent"] == "company_research"
    assert r1["company_name"] == "Infosys"
    assert r1["needs_clarification"] is False

    r2 = _deterministic_understand_query("Tell me about Tata Motors EV growth", universe=universe)
    assert r2["intent"] == "company_research"
    assert "Tata Motors" in r2["company_name"]

    r3 = _deterministic_understand_query("What about its debt?", last_company="Tata Motors", universe=universe)
    assert r3["intent"] == "company_research"
    assert r3["company_name"] == "Tata Motors"

    r4 = _deterministic_understand_query("What are the biggest risks here?", last_company=None, universe=universe)
    assert r4["intent"] == "clarify_company"
    assert r4["needs_clarification"] is True

    r5 = _deterministic_understand_query("hello", universe=universe)
    assert r5["intent"] == "greeting"
    assert r5["needs_clarification"] is True


def test_rag_pipeline_chat_nonexistent_company_asks_for_clarification(tmp_path, monkeypatch):
    import rag.pipeline as pipe_mod
    import rag.retrieval as ret_mod

    monkeypatch.setattr(pipe_mod, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(ret_mod, "INDEX_DIR", tmp_path)

    with patch.dict(os.environ, {"TAVILY_API_KEY": "fake-tavily-key", "LLM_PROVIDER": "none"}, clear=False):
        with patch.object(pipe_mod, "HybridRetriever") as MockRet:
            real_ret = HybridRetriever(embedding_model=FakeEmbeddingModel(dim=8))
            MockRet.return_value = real_ret
            pipeline = DynamicRAGPipeline()

            # Simulate Tavily finding no matching web sources for a fake company
            with patch.object(pipeline.discovery, "discover", return_value=[]):
                res = pipeline.chat(
                    question="Tell me about ZorgblorpXYZ Industries",
                    force_live=True,
                )

    assert res["company_not_found"] is True
    assert res["needs_clarification"] is True
    assert res["company"] is None
    assert "ZorgblorpXYZ Industries" in res["answer"]


def test_api_chat_natural_language_without_symbol(temp_app):
    client = temp_app.app.test_client()
    fake_result = {
        "symbol": "TCS",
        "company": "Tata Consultancy Services",
        "intent": "company_research",
        "answer": "TCS reported steady deal wins [1].",
        "citations": [{"source_number": 1, "document": "TCS Update", "source_url": "https://www.tcs.com"}],
        "retrieval_mode": "live_web",
        "sources_processed": 1,
        "errors": [],
        "needs_clarification": False,
        "company_not_found": False,
        "insufficient_evidence": False,
    }
    with patch.object(temp_app, "rag_pipeline", None):
        with patch("app.DynamicRAGPipeline") as MockPipe:
            MockPipe.return_value.chat.return_value = fake_result
            res = client.post(
                "/api/chat",
                json={
                    "question": "How is TCS doing?",
                    "history": [],
                    "last_company": None,
                    "force_live": True,
                },
            )

    assert res.status_code == 200
    payload = res.get_json()
    assert payload["ok"] is True
    assert payload["company"] == "Tata Consultancy Services"
    assert payload["intent"] == "company_research"
    assert payload["needs_clarification"] is False
    assert payload["company_not_found"] is False
    MockPipe.return_value.chat.assert_called_once()
