
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parent.parent
UNIVERSE_PATH = BASE_DIR / "universe.json"

load_dotenv(BASE_DIR / ".env")


class SourceDiscovery:

    SEARCH_URL = "https://api.tavily.com/search"

    def __init__(self):
        with open(UNIVERSE_PATH, "r", encoding="utf-8") as file:
            self.universe = json.load(file)["symbols"]

        self.api_key = os.getenv("TAVILY_API_KEY")

        if not self.api_key:
            raise ValueError("TAVILY_API_KEY missing from .env")

    def get_company(self, symbol):
        for company in self.universe:
            if company["symbol"].upper() == symbol.upper():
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

    def search_web(self, query):
        payload = {
            "api_key": self.api_key,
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
    
    
    
    
    def get_source_tier(self, url, symbol=None):
        """Classify sources using verified hostname boundaries."""

        try:
            hostname = (urlparse(url).hostname or "").lower()
        except ValueError:
            return 0

        if not hostname:
            return 0

        def matches_domain(domain):
            return (
                hostname == domain
                or hostname.endswith("." + domain)
            )

        # Search-engine and search-provider pages are not evidence.
        excluded_domains = [
            "tavily.com",
            "google.com"
        ]

        if any(matches_domain(domain) for domain in excluded_domains):
            return 0

        # Official exchange and regulatory sources.
        regulatory_domains = [
            "nseindia.com",
            "bseindia.com",
            "sebi.gov.in"
        ]

        if any(matches_domain(domain) for domain in regulatory_domains):
            return 3

        # Company-specific official domains.
        company_domains = {
            "INFY": ["infosys.com"],
            "RELIANCE": ["ril.com"],
            "TCS": ["tcs.com"],
            "HDFCBANK": ["hdfcbank.com"],
            "ICICIBANK": ["icicibank.com"]
        }

        if symbol:
            domains = company_domains.get(symbol.upper(), [])

            if any(matches_domain(domain) for domain in domains):
                return 3

        return 1


    def calculate_source_score(self, result):
        relevance = float(result.get("relevance_score", 0))
        tier = result.get("source_tier", 1)

        reliability_boost = {
            3: 0.15,
            1: 0.0,
            0: -0.5
        }

        return relevance + reliability_boost.get(tier, 0)


    def discover(self, symbol, question):
        company = self.get_company(symbol)
        queries = self.build_queries(symbol, question)

        all_sources = {}
        
        for query in queries:
            results = self.search_web(query)

            for result in results:
                url = result.get("url")

                if not url:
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
    "source_tier": self.get_source_tier(url, symbol),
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
        