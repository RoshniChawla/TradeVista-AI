
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
UNIVERSE_PATH = BASE_DIR / "universe.json"

load_dotenv(BASE_DIR / ".env")


class SourceDiscovery:

    SEARCH_URL = "https://api.tavily.com/search"

    REGULATORY_DOMAINS = [
        "nseindia.com",
        "bseindia.com",
        "sebi.gov.in"
    ]

    EXCLUDED_DOMAINS = [
        "tavily.com",
        "google.com"
    ]

    def __init__(self):

        with open(UNIVERSE_PATH, "r", encoding="utf-8") as file:
            self.universe = json.load(file)["symbols"]

        self.api_key = (os.getenv("TAVILY_API_KEY") or "").strip() or None

    def is_configured(self):
        return bool(self.api_key)

    @staticmethod
    def _normalize_symbol(symbol):
        if not isinstance(symbol, str):
            return ""
        cleaned = symbol.strip().upper()
        for suffix in (".NS", ".BO"):
            if cleaned.endswith(suffix):
                cleaned = cleaned[:-len(suffix)]
        return cleaned.strip()

    def get_company(self, symbol):
        target = self._normalize_symbol(symbol)

        for company in self.universe:
            if self._normalize_symbol(company["symbol"]) == target:
                return company

        raise ValueError(f"Unknown stock symbol: {symbol}")

    def build_queries(self, symbol, question):

        company = self.get_company(symbol)
        name = company["name"]

        return [
            f"{name} {question} official company information",
            f"{name} annual report quarterly financial results",
            f"{name} NSE BSE corporate filings announcements"
        ]

    @staticmethod
    def matches_domain(hostname, domain):

        hostname = hostname.lower().strip(".")
        domain = domain.lower().strip(".")

        return (
            hostname == domain
            or hostname.endswith("." + domain)
        )

    def get_source_tier(self, url, symbol=None):
        """
        Classify sources using hostname boundaries.

        Tier 3: Official company and regulatory sources.
        Tier 1: Other third-party sources.
        Tier 0: Excluded search-provider sources or invalid URLs.
        """

        try:
            parsed_url = urlparse(url)

            if parsed_url.scheme not in ("http", "https"):
                return 0

            hostname = (parsed_url.hostname or "").lower()

        except (ValueError, AttributeError):
            return 0

        if not hostname:
            return 0

        # Exclude search-provider domains.
        if any(
            self.matches_domain(hostname, domain)
            for domain in self.EXCLUDED_DOMAINS
        ):
            return 0

        # Official regulatory sources.
        if any(
            self.matches_domain(hostname, domain)
            for domain in self.REGULATORY_DOMAINS
        ):
            return 3

        # Official company domains from universe.json.
        if symbol:

            try:
                company = self.get_company(symbol)
            except ValueError:
                return 0

            official_domains = company.get("official_domains", [])

            if any(
                self.matches_domain(hostname, domain)
                for domain in official_domains
            ):
                return 3

        # Other third-party sources.
        return 1

    def calculate_source_score(self, result):

        relevance = float(result.get("relevance_score", 0))
        tier = result.get("source_tier", 1)

        reliability_boost = {
            3: 0.15,
            1: 0.0,
            0: -0.5
        }

        return relevance + reliability_boost.get(tier, -0.5)

    def search_web(self, query):
        api_key = self.api_key or (os.getenv("TAVILY_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("TAVILY_API_KEY is not configured; skipping web discovery.")

        payload = {
            "api_key": api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": 5,
            "include_answer": False
        }

        response = requests.post(
            self.SEARCH_URL,
            json=payload,
            timeout=30
        )

        response.raise_for_status()

        return response.json().get("results", [])

    def discover(self, symbol, question):
        symbol = self._normalize_symbol(symbol)
        company = self.get_company(symbol)
        queries = self.build_queries(symbol, question)

        all_sources = {}

        for query in queries:

            results = self.search_web(query)

            for result in results:

                url = result.get("url")

                if not url:
                    continue

                source_tier = self.get_source_tier(url, symbol)

                # Do not ingest excluded sources.
                if source_tier == 0:
                    continue

                all_sources[url] = {
                    "company": company["name"],
                    "symbol": company["symbol"],
                    "sector": company["sector"],
                    "title": result.get("title", ""),
                    "url": url,
                    "snippet": result.get("content", ""),
                    "relevance_score": result.get("score", 0),
                    "published_date": result.get("published_date"),
                    "source_tier": source_tier,
                    "query": query
                }

        sources = list(all_sources.values())

        for source in sources:
            source["final_score"] = self.calculate_source_score(source)

        return sorted(
            sources,
            key=lambda item: item["final_score"],
            reverse=True
        )


if __name__ == "__main__":

    discovery = SourceDiscovery()

    results = discovery.discover(
        symbol="RELIANCE",
        question="What are the major business risks?"
    )

    for source in results:

        print("\nTITLE:", source["title"])
        print("URL:", source["url"])
        print("RELEVANCE:", source["relevance_score"])
        print("PUBLISHED DATE:", source["published_date"])
        print("SOURCE TIER:", source["source_tier"])
        print("FINAL SCORE:", source["final_score"])
        print("SNIPPET:", source["snippet"][:300])
