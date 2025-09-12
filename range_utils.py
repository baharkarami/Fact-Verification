from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Optional, Tuple
import re


@dataclass
class Range:
    """
    Structured representation of a numeric or date range.
    - For numeric ranges, start/end are floats
    - For date ranges, start/end are datetime.date
    """
    start: object
    end: object
    kind: str  # 'number' | 'date'
    raw_text: str

# Methods for comparing ranges
    def is_identical_to(self, other: "Range") -> bool:
        return (
            self.kind == other.kind and
            self._to_scalar(self.start) == self._to_scalar(other.start) and
            self._to_scalar(self.end) == self._to_scalar(other.end)
        )
# Check if this range fully contains another range
    def contains(self, other: "Range") -> bool:
        if self.kind != other.kind:
            return False
        self_s = self._to_scalar(self.start)
        self_e = self._to_scalar(self.end)
        other_s = self._to_scalar(other.start)
        other_e = self._to_scalar(other.end)
        return self_s <= other_s and self_e >= other_e

# Check if this range overlaps with another range
    def disjoint_with(self, other: "Range") -> bool:
        if self.kind != other.kind:
            return False
        self_s = self._to_scalar(self.start)
        self_e = self._to_scalar(self.end)
        other_s = self._to_scalar(other.start)
        other_e = self._to_scalar(other.end)
        return self_e < other_s or other_e < self_s

# Check if this range partially overlaps with another range
    @staticmethod
    def _to_scalar(value: object) -> float:
        if isinstance(value, date):
            return float(value.toordinal()) # Convert date to ordinal for comparison
        if isinstance(value, (int, float)):
            return float(value)
        raise TypeError("Unsupported range endpoint type")


# Regex patterns for explicit ranges
_DASH_CHARS = r"\-|–|—"
_RANGE_SEP = rf"(?:{_DASH_CHARS}|to|through|until)" # -, –, —, to, through, until

_RE_BETWEEN = re.compile(r"\bbetween\s+(?P<a>[^,;]+?)\s+and\s+(?P<b>[^,;]+?)\b", re.IGNORECASE) # between X and Y
_RE_FROM_TO = re.compile(r"\bfrom\s+(?P<a>[^,;]+?)\s+to\s+(?P<b>[^,;]+?)\b", re.IGNORECASE) # from X to Y, from X - Y
# X - Y, X to Y, X through Y, X until Y, also handles dates like "January 1, 2020 - December 31, 2020", "2020/01/01 to 2020/12/31", etc.
_RE_A_SEP_B = re.compile(rf"\b(?P<a>\d{{1,4}}(?:[\./]\d{{1,2}}(?:[\./]\d{{1,2}})?)?|[A-Za-z]+\s+\d{{1,2}},?\s+\d{{2,4}}|[A-Za-z]+\s+\d{{4}})\s*(?:{_RANGE_SEP})\s*(?P<b>\d{{1,4}}(?:[\./]\d{{1,2}}(?:[\./]\d{{1,2}})?)?|[A-Za-z]+\s+\d{{1,2}},?\s+\d{{2,4}}|[A-Za-z]+\s+\d{{4}})\b", re.IGNORECASE)

# Parse ranges from text
def _strip_ordinal_suffix(num_str: str) -> str:
    return re.sub(r"(?i)(st|nd|rd|th)$", "", num_str.strip())

# Main function to parse ranges
def _parse_number(text: str) -> Optional[float]:
    clean = _strip_ordinal_suffix(text)
    clean = clean.replace(",", "").strip()
    # decades like 1990s
    if re.fullmatch(r"\d{4}s", clean):
        year = int(clean[:-1])
        return float(year)
    # plain int/float
    m = re.fullmatch(r"\d+(?:\.\d+)?", clean)
    if m:
        try:
            return float(clean)
        except ValueError:
            return None
    # 4-digit year inside text like "in 1990"
    m2 = re.search(r"\b(\d{4})\b", clean)
    if m2:
        return float(m2.group(1))
    return None


_MONTHS = {
    m.lower(): i for i, m in enumerate(
        [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ], start=1
    )
}


def _parse_date(text: str) -> Optional[date]:
    t = text.strip()
    # Try common formats
    fmts = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%Y-%m",
        "%Y/%m",
        "%B %d, %Y",
        "%b %d, %Y",
        "%B %Y",
        "%b %Y",
        "%Y",
    ]
    for fmt in fmts:
        try:
            dt = datetime.strptime(t, fmt)
            # If only year/month available, default day to 1
            if fmt in {"%Y", "%B %Y", "%b %Y", "%Y-%m", "%Y/%m"}:
                return date(dt.year, dt.month if fmt not in {"%Y"} else 1, 1)
            return date(dt.year, dt.month, dt.day)
        except Exception:
            pass
    # Try forms like "April 1990" without comma
    m = re.fullmatch(r"(?i)([A-Za-z]+)\s+(\d{4})", t)
    if m:
        month = _MONTHS.get(m.group(1).lower())
        if month:
            return date(int(m.group(2)), month, 1)
    # Try plain 4-digit year
    m2 = re.fullmatch(r"\d{4}", t)
    if m2:
        return date(int(t), 1, 1)
    return None


def parse_range_from_text(text: str) -> Optional[Range]:
    """
    Parse a span-like text as a numeric/date range or a single value coerced to a range.
    Returns Range or None if parsing fails.
    """
    s = text.strip()
    # Explicit range forms
    for regex in (_RE_FROM_TO, _RE_BETWEEN, _RE_A_SEP_B):
        m = regex.search(s)
        if m:
            a = m.group("a").strip()
            b = m.group("b").strip()
            # Try dates first
            da = _parse_date(a)
            db = _parse_date(b)
            if da and db:
                if da > db:
                    da, db = db, da
                return Range(start=da, end=db, kind="date", raw_text=m.group(0))
            # Fallback to numbers
            na = _parse_number(a)
            nb = _parse_number(b)
            if na is not None and nb is not None:
                if na > nb:
                    na, nb = nb, na
                return Range(start=na, end=nb, kind="number", raw_text=m.group(0))
    # Single value as degenerate range
    d = _parse_date(s)
    if d:
        return Range(start=d, end=d, kind="date", raw_text=s)
    n = _parse_number(s)
    if n is not None:
        return Range(start=n, end=n, kind="number", raw_text=s)
    return None


def find_ranges(text: str) -> List[Tuple[int, int, Range]]:
    """
    Find explicit numeric/date ranges within text and return their spans (start_idx, end_idx, Range).
    Only explicit ranges are returned here (not single values).
    """
    results: List[Tuple[int, int, Range]] = []
    for regex in (_RE_FROM_TO, _RE_BETWEEN, _RE_A_SEP_B):
        for m in regex.finditer(text):
            rng = parse_range_from_text(m.group(0))
            if rng and (rng.start != rng.end):
                results.append((m.start(), m.end(), rng))
    # Deduplicate overlapping by keeping the longest span
    results.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    filtered: List[Tuple[int, int, Range]] = []
    last_end = -1
    for s_idx, e_idx, rng in results:
        if s_idx >= last_end:
            filtered.append((s_idx, e_idx, rng))
            last_end = e_idx
    return filtered




