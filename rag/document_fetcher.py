
import hashlib
import ipaddress
import socket
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, urljoin

import pymupdf
import requests
from bs4 import BeautifulSoup


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "knowledge_base" / "documents" / "cache"

MAX_DOWNLOAD_SIZE = 25 * 1024 * 1024  # 25 MB
REQUEST_TIMEOUT = 30


class DocumentFetcher:

    def __init__(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def validate_url(self, url):
        """Allow public HTTP/HTTPS URLs only."""
        try:
            parsed = urlparse(url)

            if parsed.scheme not in ("http", "https"):
                return False

            hostname = parsed.hostname

            if not hostname:
                return False

            if hostname.lower() in ("localhost",):
                return False

            addresses = socket.getaddrinfo(
                hostname, None, type=socket.SOCK_STREAM
            )

            for address in addresses:
                ip = ipaddress.ip_address(address[4][0])

                if not ip.is_global:
                    return False

            return True

        except (ValueError, OSError):
            return False

    def fetch(self, url):
        """Fetch a public HTML page or PDF."""

        if not self.validate_url(url):
            raise ValueError("URL is invalid or points to a non-public host.")

        response = requests.get(
            url,
            timeout=REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=True,
            headers={
                "User-Agent": "TradeVistaResearchBot/1.0"
            }
        )

        try:
            response.raise_for_status()

            # Validate the final URL after redirects.
            if not self.validate_url(response.url):
                raise ValueError("Redirected URL is not allowed.")

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            content_length = response.headers.get("Content-Length")

            if content_length and int(content_length) > MAX_DOWNLOAD_SIZE:
                raise ValueError("Document exceeds the 25 MB size limit.")

            content = bytearray()

            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue

                content.extend(chunk)

                if len(content) > MAX_DOWNLOAD_SIZE:
                    raise ValueError("Document exceeds the 25 MB size limit.")

            content = bytes(content)

            fetched_at = datetime.now(timezone.utc).isoformat()

            if (
                "application/pdf" in content_type
                or content[:5] == b"%PDF-"
            ):
                return self._extract_pdf(
                    content, response.url, fetched_at
                )

            if (
                "text/html" in content_type
                or "application/xhtml+xml" in content_type
            ):
                return self._extract_html(
                    content, response.url, fetched_at
                )

            raise ValueError(
                f"Unsupported content type: {content_type}"
            )

        finally:
            response.close()
            
        
    def _extract_publication_date(self, soup):
        """Extract publication date from common HTML metadata fields."""
        if not soup:
            return None

        meta_names = [
            "article:published_time",
            "datePublished",
            "date",
            "publishdate",
            "pubdate",
            "DC.date",
        ]

        for name in meta_names:
            tag = soup.find("meta", attrs={"property": name})
            if not tag:
                tag = soup.find("meta", attrs={"name": name})
            if tag and tag.get("content"):
                return tag["content"].strip()

        # Check structured JSON-LD metadata.
        import json

        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or script.get_text())
                items = data if isinstance(data, list) else [data]
                for entry in items:
                    if not isinstance(entry, dict):
                        continue
                    date = entry.get("datePublished") or entry.get("dateCreated")
                    if date:
                        return str(date)
                    graph = entry.get("@graph")
                    if isinstance(graph, list):
                        for node in graph:
                            if isinstance(node, dict):
                                node_date = node.get("datePublished") or node.get("dateCreated")
                                if node_date:
                                    return str(node_date)
            except (ValueError, TypeError):
                continue

        return None

    def _extract_html(self, content, url, fetched_at):
        """Extract readable text from an HTML page."""

        soup = BeautifulSoup(content, "html.parser")

        title = (
            soup.title.get_text(" ", strip=True)
            if soup.title else ""
        )

        for element in soup([
            "script", "style", "nav", "footer",
            "header", "noscript", "iframe", "svg"
        ]):
            element.decompose()

        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.body
            or soup
        )

        text = main_content.get_text(" ", strip=True)
        
        publication_date = self._extract_publication_date(soup)

        return {
            "title": title,
            "source_url": url,
            "content_type": "html",
            "fetched_at": fetched_at,
            "publication_date": publication_date,
            "text": text,
            "pages": []
        }

    def _extract_pdf(self, content, url, fetched_at):
        """Save and extract text from a PDF."""

        file_hash = hashlib.sha256(url.encode()).hexdigest()

        pdf_path = CACHE_DIR / f"{file_hash}.pdf"
        pdf_path.write_bytes(content)

        pages = []
                    
                    
        with pymupdf.open(stream=content, filetype="pdf") as pdf:

        # Extract PDF metadata
            pdf_metadata = pdf.metadata or {}

            publication_date = (
                pdf_metadata.get("creationDate")
                or pdf_metadata.get("modDate")
            )

            # Extract text page by page
            for page_number, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()

                if page_text:
                    pages.append({
                        "page": page_number,
                        "text": page_text
                    })

        return {
            "title": Path(urlparse(url).path).name or "document.pdf",
            "source_url": url,
            "content_type": "pdf",
            "fetched_at": fetched_at,
            "publication_date": publication_date,
            "text": "\n".join(
                page["text"] for page in pages
            ),
            "pages": pages,
            "local_path": str(pdf_path)
        }
