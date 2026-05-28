"""
SEC 10-K section extraction from Apple HTML filings.

Parses cleaned document text (not raw HTML offsets) to avoid TOC/body misalignment.
Uses chained Item markers so each section starts after the previous Item header.
"""

import re
from typing import Optional

from bs4 import BeautifulSoup

MIN_SECTION_CHARS = 1000
MIN_REVENUE_CHARS = 400

ITEM_1A = re.compile(r"item\s*1a\.?\s*risk\s*factors", re.IGNORECASE)
ITEM_7 = re.compile(
    r"item\s*7\.?\s*management(?:['\u2019]s|\s+)?s?\s*discussion",
    re.IGNORECASE,
)
ITEM_7A = re.compile(
    r"item\s*7a\.?\s*quantitative\s+and\s+qualitative",
    re.IGNORECASE,
)
ITEM_8 = re.compile(
    r"item\s*8\.?\s*financial\s+statements",
    re.IGNORECASE,
)
ITEM_9 = re.compile(
    r"item\s*9\.?\s*changes\s+in\s+and\s+disagreements",
    re.IGNORECASE,
)

REVENUE_START_PATTERNS = [
    re.compile(r"segment\s+operating\s+performance", re.IGNORECASE),
    re.compile(r"products\s+and\s+services\s+performance", re.IGNORECASE),
    re.compile(r"net\s+sales\s+by\s+reportable\s+segment", re.IGNORECASE),
    re.compile(r"net\s+sales\s+by\s+segment", re.IGNORECASE),
    re.compile(r"net\s+sales\s+by\s+categor", re.IGNORECASE),
]

REVENUE_END_PATTERNS = [
    re.compile(r"operating\s+expenses", re.IGNORECASE),
    re.compile(r"research\s+and\s+development", re.IGNORECASE),
    re.compile(r"liquidity\s+and\s+capital\s+resources", re.IGNORECASE),
]

SEGMENT_TABLE_ROW = re.compile(
    r"(Americas|Europe|Greater China|Japan|Rest of Asia Pacific)\s+"
    r"\$?\s*([\d,]+)\s+"
    r"(\(?\d+\)?\s*%)\s+"
    r"\$?\s*([\d,]+)",
    re.IGNORECASE,
)

TOTAL_NET_SALES_ROW = re.compile(
    r"Total\s+net\s+sales\s+\$?\s*([\d,]+)\s+(\(?\d+\)?\s*%)\s+\$?\s*([\d,]+)",
    re.IGNORECASE,
)


def read_html_file(filepath: str) -> str:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(filepath, "r", encoding="cp1252") as f:
            return f.read()


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _last_match_after(
    text: str,
    pattern: re.Pattern[str],
    min_pos: int = 0,
) -> Optional[re.Match[str]]:
    matches = [
        m for m in pattern.finditer(text)
        if m.start() >= min_pos
    ]

    if not matches:
        return None

    return matches[-1]


def find_item_boundaries(text: str) -> dict[str, int]:
    """
    Locate body (non-TOC) Item headers by taking the last match at or after
    the previous Item's position.
    """
    boundaries: dict[str, int] = {}
    min_pos = 0

    markers = [
        ("item_1a", ITEM_1A),
        ("item_7", ITEM_7),
        ("item_7a", ITEM_7A),
        ("item_8", ITEM_8),
        ("item_9", ITEM_9),
    ]

    for key, pattern in markers:
        match = _last_match_after(text, pattern, min_pos)

        if match is None:
            continue

        boundaries[key] = match.start()
        min_pos = match.start() + 1

    return boundaries


def _parse_amount(value: str) -> int:
    return int(value.replace(",", ""))


def _parse_pct(value: str) -> int:
    cleaned = value.replace(" ", "").replace("%", "")

    if cleaned.startswith("(") and cleaned.endswith(")"):
        return -int(cleaned[1:-1])

    return int(cleaned)


def build_geographic_segment_summary(text: str) -> str:
    """
    Parse geographic segment table rows into an explicit summary so the LLM
    can distinguish highest % growth vs largest dollar contribution.
    """
    rows = []

    for match in SEGMENT_TABLE_ROW.finditer(text):
        name, current, pct, prior = match.groups()
        current_amt = _parse_amount(current)
        prior_amt = _parse_amount(prior)
        pct_val = _parse_pct(pct)
        dollar_change = current_amt - prior_amt

        rows.append({
            "name": name.strip(),
            "current": current_amt,
            "prior": prior_amt,
            "pct": pct.strip(),
            "pct_val": pct_val,
            "dollar_change": dollar_change,
        })

    if not rows:
        return ""

    total_match = TOTAL_NET_SALES_ROW.search(text)
    total_line = ""

    if total_match:
        total_current = _parse_amount(total_match.group(1))
        total_prior = _parse_amount(total_match.group(3))
        total_change = total_current - total_prior
        total_line = (
            f"Total net sales: ${total_current:,}M vs ${total_prior:,}M "
            f"({total_match.group(2).strip()}, ${total_change:+,}M change).\n"
        )

    by_pct = sorted(rows, key=lambda r: r["pct_val"], reverse=True)
    by_dollar = sorted(rows, key=lambda r: r["dollar_change"], reverse=True)

    lines = [
        "STRUCTURED SEGMENT SUMMARY (parsed from filing tables):",
        total_line,
        "Geographic segments (current year vs prior year):",
    ]

    for row in rows:
        lines.append(
            f"- {row['name']}: ${row['current']:,}M "
            f"({row['pct']} YoY) vs ${row['prior']:,}M "
            f"[${row['dollar_change']:+,}M absolute change]"
        )

    lines.extend([
        "",
        (
            f"Highest YoY growth rate: {by_pct[0]['name']} "
            f"({by_pct[0]['pct']})."
        ),
        (
            f"Largest absolute dollar increase: {by_dollar[0]['name']} "
            f"(${by_dollar[0]['dollar_change']:+,}M)."
        ),
        (
            "Note: 'contributed most to growth' usually means the largest "
            "dollar increase, not the highest percentage."
        ),
    ])

    return "\n".join(lines)


def enrich_revenue_section(revenue_text: str) -> str:
    summary = build_geographic_segment_summary(revenue_text)

    if not summary:
        return revenue_text

    return f"{summary}\n\n---\n\n{revenue_text}"


def extract_revenue_subsection(mda_text: str) -> Optional[str]:
    """Extract MD&A revenue / segment performance subsection."""
    start_positions = []

    for pattern in REVENUE_START_PATTERNS:
        match = pattern.search(mda_text)

        if match is not None:
            start_positions.append(match.start())

    if not start_positions:
        return None

    start = min(start_positions)
    end = len(mda_text)

    for pattern in REVENUE_END_PATTERNS:
        match = pattern.search(mda_text, pos=start + MIN_REVENUE_CHARS)

        if match is not None:
            end = min(end, match.start())

    subsection = mda_text[start:end].strip()

    if len(subsection) < MIN_REVENUE_CHARS:
        return None

    return enrich_revenue_section(subsection)


def extract_sections_from_text(text: str) -> list[dict[str, str]]:
    """
    Return ordered sections:
    risk_factors, management_discussion, revenue, financial_statements.
    """
    bounds = find_item_boundaries(text)

    if "item_1a" not in bounds or "item_7" not in bounds:
        return []

    item_1a = bounds["item_1a"]
    item_7 = bounds["item_7"]
    item_7a = bounds.get("item_7a")
    item_8 = bounds.get("item_8")
    item_9 = bounds.get("item_9")

    mda_end = item_7a if item_7a is not None else item_8
    fin_end = item_9 if item_9 is not None else len(text)

    if mda_end is None or item_8 is None:
        return []

    sections: list[dict[str, str]] = []

    risk_text = text[item_1a:item_7].strip()
    if len(risk_text) >= MIN_SECTION_CHARS:
        sections.append({
            "section": "risk_factors",
            "text": risk_text,
        })

    mda_text = text[item_7:mda_end].strip()
    if len(mda_text) >= MIN_SECTION_CHARS:
        sections.append({
            "section": "management_discussion",
            "text": mda_text,
        })

    revenue_text = extract_revenue_subsection(mda_text)
    if revenue_text:
        sections.append({
            "section": "revenue",
            "text": revenue_text,
        })

    fin_text = text[item_8:fin_end].strip()
    if len(fin_text) >= MIN_SECTION_CHARS:
        sections.append({
            "section": "financial_statements",
            "text": fin_text,
        })

    return sections


def extract_sections_from_html(html: str) -> list[dict[str, str]]:
    text = html_to_text(html)
    return extract_sections_from_text(text)
