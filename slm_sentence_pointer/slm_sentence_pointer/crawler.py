"""
Polite, robots.txt-compliant public banking FAQ & MITC crawler for:
- Axis Bank (public Help Center / FAQs / Product terms)
- HDFC Bank (public FAQs / Help / MITC guides)
- ICICI Bank (public FAQs / Help Center / Digital banking guides)
- RBI (Reserve Bank of India public Master Direction FAQs — already bank-neutral)
- NPCI (National Payments Corporation of India public UPI / IMPS / NACH / RuPay FAQs)

Excludes login portals, dynamic merchant promos/deals, branch/ATM/IFSC directory pages,
investor relations, press releases, and career pages.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import deque
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

from .segmenter import html_to_structured_blocks


DEFAULT_USER_AGENT = "SLMAgentsBankingResearchBot/1.0 (+https://www.slmagents.ai)"

# Curated public FAQ & help-center seeds per source
BANKING_SOURCE_CONFIGS: Dict[str, dict] = {
    "axis": {
        "label": "Axis Bank Public FAQs",
        "allowed_domains": {"www.axisbank.com", "axisbank.com"},
        "seeds": [
            "https://www.axisbank.com/support",
            "https://www.axisbank.com/retail/accounts/savings-account/faqs",
            "https://www.axisbank.com/retail/deposits/fixed-deposits/faqs",
            "https://www.axisbank.com/retail/deposits/recurring-deposits/faqs",
            "https://www.axisbank.com/retail/cards/credit-card/faqs",
            "https://www.axisbank.com/retail/cards/debit-cards/faqs",
            "https://www.axisbank.com/retail/loans/personal-loan/faqs",
            "https://www.axisbank.com/retail/loans/home-loan/faqs",
            "https://www.axisbank.com/bank-smart/internet-banking/faqs",
            "https://www.axisbank.com/nri/accounts/faqs",
        ],
        "allow_path_regex": r"/(support|faq|faqs|retail|nri|bank-smart|charge|mitc|terms|grievance)",
    },
    "hdfc": {
        "label": "HDFC Bank Public FAQs",
        "allowed_domains": {"www.hdfcbank.com", "hdfcbank.com"},
        "seeds": [
            "https://www.hdfcbank.com/personal/need-help/faqs",
            "https://www.hdfcbank.com/personal/save/accounts/savings-accounts",
            "https://www.hdfcbank.com/personal/save/deposits/fixed-deposit",
            "https://www.hdfcbank.com/personal/save/deposits/recurring-deposit",
            "https://www.hdfcbank.com/personal/pay/cards/credit-cards",
            "https://www.hdfcbank.com/personal/pay/cards/debit-cards",
            "https://www.hdfcbank.com/personal/pay/money-transfer",
            "https://www.hdfcbank.com/personal/borrow/popular-loans/personal-loan",
            "https://www.hdfcbank.com/nri-banking",
        ],
        "allow_path_regex": r"/(personal|nri-banking|need-help|faq|faqs|ways-to-bank|fees-and-charges|mitc)",
    },
    "icici": {
        "label": "ICICI Bank Public FAQs",
        "allowed_domains": {"www.icicibank.com", "icicibank.com"},
        "seeds": [
            "https://www.icicibank.com/help",
            "https://www.icicibank.com/personal-banking/accounts/savings-account/faqs",
            "https://www.icicibank.com/personal-banking/deposits/fixed-deposit/faqs",
            "https://www.icicibank.com/personal-banking/deposits/recurring-deposits/faqs",
            "https://www.icicibank.com/personal-banking/cards/credit-card/faqs",
            "https://www.icicibank.com/personal-banking/cards/debit-card/faqs",
            "https://www.icicibank.com/personal-banking/loans/personal-loan/faqs",
            "https://www.icicibank.com/personal-banking/insta-banking/internet-banking/faqs",
            "https://www.icicibank.com/nri-banking/faqs",
        ],
        "allow_path_regex": r"/(help|faq|faqs|personal-banking|nri-banking|service-charges|mitc|customer-care)",
    },
    "rbi": {
        "label": "RBI Master Direction Public FAQs",
        "allowed_domains": {"www.rbi.org.in", "rbi.org.in"},
        "seeds": [
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=116",  # KYC Master Direction
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=87",   # NEFT System
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=65",   # RTGS System
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=92",   # Credit & Debit Cards Master Direction
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=147",  # Safe Deposit Locker Revised Rules
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=141",  # Reserve Bank Integrated Ombudsman Scheme
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=129",  # Prepaid Payment Instruments (PPIs)
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=153",  # Digital Lending Guidelines
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=77",   # NRE / NRO / FCNR(B) Deposit Accounts
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=115",  # Liberalised Remittance Scheme (LRS)
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=60",   # Cheque Truncation System (CTS) & Positive Pay
            "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=157",  # Credit Information Reporting & Compensation
        ],
        "allow_path_regex": r"/(Scripts/FAQ|commonman)",
    },
    "npci": {
        "label": "NPCI Public UPI / IMPS / NACH / RuPay / BBPS FAQs",
        "allowed_domains": {"www.npci.org.in", "npci.org.in"},
        "seeds": [
            "https://www.npci.org.in/what-we-do/upi/faqs",
            "https://www.npci.org.in/what-we-do/upi-lite/faqs",
            "https://www.npci.org.in/what-we-do/upi-autopay/faqs",
            "https://www.npci.org.in/what-we-do/credit-card-on-upi/faqs",
            "https://www.npci.org.in/what-we-do/imps/faqs",
            "https://www.npci.org.in/what-we-do/nach/faqs",
            "https://www.npci.org.in/what-we-do/rupay/faqs",
            "https://www.npci.org.in/what-we-do/bharat-billpay/faqs",
            "https://www.npci.org.in/what-we-do/cts/faqs",
            "https://www.npci.org.in/what-we-do/aeps/faqs",
        ],
        "allow_path_regex": r"/what-we-do/.+/(faq|faqs|product-overview)",
    },
}

# Paths we NEVER crawl: promos, offers, IFSC/branch SEO farms, investor relations, auth/login
GLOBAL_DENY_PATH_RE = re.compile(
    r"(?:/offers?\b|/deals?\b|/grab-deals|/smartbuy|/promo|/campaign|"
    r"/branch-locator|/atm-locator|/ifsc-code|/micr-code|/locate-us|"
    r"/investor-relations|/shareholder|/annual-report|/careers?\b|/jobs?\b|"
    r"/media-center|/press-release|/blog/lifestyle|/login|/netbanking-login|"
    r"\.(?:jpg|jpeg|png|gif|webp|svg|mp4|mp3|zip|exe|apk|ipa|css|js)(?:\?|$))",
    re.IGNORECASE,
)


@dataclass
class CrawledDocumentChunk:
    chunk_id: str
    source: str
    url: str
    title: str
    section: str
    text: str
    faq_question: Optional[str] = None
    content_type: str = "passage"  # "passage" or "faq_pair"

    def to_dict(self) -> dict:
        return asdict(self)


def extract_jsonld_faqs(html: str, page_title: str = "") -> List[Tuple[str, str, str]]:
    """
    Extracts structured Schema.org FAQPage Q&A pairs embedded inside <script type="application/ld+json">,
    which Axis, HDFC, and ICICI heavily use for accordion FAQs.
    Returns list of (section, question, clean_answer).
    """
    if BeautifulSoup is None:
        return []
    soup = BeautifulSoup(html, "lxml")
    faqs: List[Tuple[str, str, str]] = []

    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw = (script.string or script.get_text() or "").strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except Exception:
            continue

        nodes = payload if isinstance(payload, list) else [payload]
        expanded = []
        for n in nodes:
            if isinstance(n, dict) and "@graph" in n and isinstance(n["@graph"], list):
                expanded.extend(n["@graph"])
            elif isinstance(n, dict):
                expanded.append(n)

        for obj in expanded:
            if not isinstance(obj, dict):
                continue
            obj_type = str(obj.get("@type", ""))
            if "FAQPage" not in obj_type:
                continue
            entities = obj.get("mainEntity", [])
            if isinstance(entities, dict):
                entities = [entities]
            for ent in entities:
                if not isinstance(ent, dict):
                    continue
                q_text = re.sub(r"\s+", " ", str(ent.get("name", ""))).strip()
                acc = ent.get("acceptedAnswer", {})
                a_raw = acc.get("text", "") if isinstance(acc, dict) else ""
                if a_raw and BeautifulSoup is not None:
                    a_soup = BeautifulSoup(a_raw, "lxml")
                    for br in list(a_soup.find_all("br")):
                        br.replace_with("\n")
                    for li in list(a_soup.find_all("li")):
                        li_txt = re.sub(r"\s+", " ", li.get_text(" ", strip=True)).strip()
                        if li_txt:
                            end_ch = "" if li_txt.endswith((".", "!", "?", ":", ";")) else "."
                            li.string = f"\n• {li_txt}{end_ch}\n"
                    for p_tag in list(a_soup.find_all("p")):
                        if p_tag.find("li") is None:
                            p_txt = re.sub(r"\s+", " ", p_tag.get_text(" ", strip=True)).strip()
                            if p_txt:
                                end_ch = "" if p_txt.endswith((".", "!", "?", ":", ";")) else "."
                                p_tag.string = f"\n{p_txt}{end_ch}\n"
                    lines = [re.sub(r"\s+", " ", ln).strip() for ln in a_soup.get_text("\n").split("\n")]
                    a_clean = "\n".join(ln for ln in lines if ln)
                else:
                    a_clean = re.sub(r"<[^>]+>", " ", str(a_raw)).strip()
                if q_text and len(a_clean) >= 25:
                    faqs.append((page_title, q_text, a_clean))

    return faqs


class PoliteDomainCrawler:
    """
    Polite BFS crawler respecting robots.txt, per-host rate limits, and content deduplication.
    """

    def __init__(
        self,
        sources: Sequence[str] = ("axis", "hdfc", "icici", "rbi", "npci"),
        delay_seconds: float = 2.0,
        max_pages_per_source: int = 250,
        timeout_seconds: int = 15,
        user_agent: str = DEFAULT_USER_AGENT,
        respect_robots: bool = True,
    ):
        self.sources = [s.lower() for s in sources if s.lower() in BANKING_SOURCE_CONFIGS]
        self.delay_seconds = max(0.5, float(delay_seconds))
        self.max_pages_per_source = max_pages_per_source
        self.timeout_seconds = timeout_seconds
        self.user_agent = user_agent
        self.respect_robots = respect_robots
        self._robots_cache: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._last_host_fetch: Dict[str, float] = {}
        self._seen_text_hashes: Set[str] = set()

    def _can_fetch(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parsed = urllib.parse.urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            rp = urllib.robotparser.RobotFileParser()
            robots_url = f"{origin}/robots.txt"
            try:
                req = urllib.request.Request(robots_url, headers={"User-Agent": self.user_agent})
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    lines = resp.read().decode("utf-8", errors="ignore").splitlines()
                rp.parse(lines)
                self._robots_cache[origin] = rp
            except Exception:
                self._robots_cache[origin] = None
        rp_cached = self._robots_cache[origin]
        if rp_cached is None:
            return True
        return rp_cached.can_fetch(self.user_agent, url)

    @staticmethod
    def is_allowed_banking_url(url: str, source_key: str) -> bool:
        cfg = BANKING_SOURCE_CONFIGS.get(source_key)
        if not cfg:
            return False
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False
        if parsed.netloc.lower() not in cfg["allowed_domains"]:
            return False
        path_q = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        if GLOBAL_DENY_PATH_RE.search(path_q):
            return False
        if not re.search(cfg["allow_path_regex"], path_q, flags=re.IGNORECASE):
            return False
        return True

    def _polite_get(self, url: str) -> Optional[str]:
        host = urllib.parse.urlparse(url).netloc.lower()
        now = time.time()
        elapsed = now - self._last_host_fetch.get(host, 0.0)
        if elapsed < self.delay_seconds:
            time.sleep(self.delay_seconds - elapsed)

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-IN,en;q=0.9",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                ctype = resp.headers.get("Content-Type", "").lower()
                if "html" not in ctype and "xml" not in ctype:
                    return None
                raw_bytes = resp.read(3_000_000)  # Cap at 3 MB per page
                self._last_host_fetch[host] = time.time()
                return raw_bytes.decode("utf-8", errors="ignore")
        except Exception:
            self._last_host_fetch[host] = time.time()
            return None

    def parse_html_page(self, html: str, url: str, source_key: str) -> Tuple[List[CrawledDocumentChunk], List[str]]:
        """
        Parses a single HTML page into deduplicated CrawledBankingChunk items + discovered child links.
        Can also be invoked offline on saved HTML dumps.
        """
        chunks: List[CrawledBankingChunk] = []
        out_links: List[str] = []

        page_title = ""
        if BeautifulSoup is not None:
            soup = BeautifulSoup(html, "lxml")
            if soup.title and soup.title.string:
                page_title = re.sub(r"\s+", " ", soup.title.string).strip()
            for a_tag in soup.find_all("a", href=True):
                joined = urllib.parse.urljoin(url, a_tag["href"]).split("#")[0]
                if self.is_allowed_banking_url(joined, source_key):
                    out_links.append(joined)

        # 1. Extract Schema.org FAQPage pairs first
        for sec, q_text, a_text in extract_jsonld_faqs(html, page_title=page_title):
            combined_sig = hashlib.sha1(f"{q_text.lower()}||{a_text.lower()}".encode("utf-8")).hexdigest()[:16]
            if combined_sig in self._seen_text_hashes:
                continue
            self._seen_text_hashes.add(combined_sig)
            chunks.append(
                CrawledDocumentChunk(
                    chunk_id=f"{source_key}_faq_{combined_sig}",
                    source=source_key,
                    url=url,
                    title=page_title,
                    section=sec,
                    text=a_text,
                    faq_question=q_text,
                    content_type="faq_pair",
                )
            )

        # 2. Extract structured prose + linearized tables
        for section, block_text in html_to_structured_blocks(html, default_breadcrumb=page_title):
            if len(block_text.split()) < 12:
                continue
            sig = hashlib.sha1(re.sub(r"\W+", "", block_text.lower()).encode("utf-8")).hexdigest()[:16]
            if sig in self._seen_text_hashes:
                continue
            self._seen_text_hashes.add(sig)
            chunks.append(
                CrawledDocumentChunk(
                    chunk_id=f"{source_key}_doc_{sig}",
                    source=source_key,
                    url=url,
                    title=page_title,
                    section=section,
                    text=block_text,
                    faq_question=None,
                    content_type="passage",
                )
            )

        return chunks, out_links

    def crawl_to_jsonl(self, output_jsonl_path: str) -> Dict[str, int]:
        """Runs the BFS crawl across configured sources and streams chunks to JSONL."""
        os.makedirs(os.path.dirname(os.path.abspath(output_jsonl_path)), exist_ok=True)
        stats: Dict[str, int] = {}

        with open(output_jsonl_path, "w", encoding="utf-8") as out_f:
            for source_key in self.sources:
                cfg = BANKING_SOURCE_CONFIGS[source_key]
                queue = deque(cfg["seeds"])
                visited: Set[str] = set()
                pages_fetched = 0
                chunks_saved = 0

                while queue and pages_fetched < self.max_pages_per_source:
                    url = queue.popleft().split("#")[0]
                    if url in visited or not self.is_allowed_banking_url(url, source_key):
                        continue
                    visited.add(url)

                    if not self._can_fetch(url):
                        continue

                    html = self._polite_get(url)
                    if not html:
                        continue
                    pages_fetched += 1

                    page_chunks, child_links = self.parse_html_page(html, url=url, source_key=source_key)
                    for ch in page_chunks:
                        out_f.write(json.dumps(ch.to_dict(), ensure_ascii=False) + "\n")
                        chunks_saved += 1

                    for lnk in child_links:
                        if lnk not in visited:
                            queue.append(lnk)

                stats[source_key] = chunks_saved

        return stats
