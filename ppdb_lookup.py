#!/usr/bin/env python3
"""
PPDB 2.0 Lookup Utility

Parses a local PPDB 2.0 lexical file (gz) and provides entailment lookups
for (lhs, rhs) pairs, mapping to Natural Logic Operators.

Notes:
- The full XXL/XXXL files are huge. By default we index up to a capped
  number of lines for practicality. You can increase `max_lines`.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Dict, Optional

try:
    # Optional import, used only for typing the return
    from .natural_logic_ops import NatOp
except Exception:
    NatOp = None  # type: ignore


class PPDBLookup:
    def __init__(self, ppdb_path: Optional[str] = None, max_lines: int = 500000):
        self.max_lines = max_lines
        # Default to common download location from download_assets
        default_path = Path("..") / "data" / "ppdb" / "ppdb-2.0-xxxl-lexical.extended.synonyms.uniquepairs.gz"
        self.ppdb_path = Path(ppdb_path) if ppdb_path else default_path
        self._index: Dict[tuple[str, str], str] = {}
        self._loaded = False

    def _relation_to_natop(self, relation: str) -> Optional[str]:
        rel = relation.strip().lower()
        # Common PPDB 2.0 relation labels
        if rel in {"equivalence", "equivalent"}:
            return "="
        if rel in {"forwardentailment", "forward_entailment", "entailedby"}:
            return "F"
        if rel in {"reverseentailment", "reverse_entailment", "entails"}:
            return "R"
        if rel in {"exclusion", "alternation"}:
            return "A"
        if rel in {"independence", "other", "none"}:
            return "I"
        return None

    def _parse_line(self, line: str) -> Optional[tuple[str, str, str]]:
        # Expected split format (heuristic): lhs ||| rhs ||| features
        parts = line.strip().split(" ||| ")
        if len(parts) < 3:
            return None
        lhs = parts[0].strip().lower()
        rhs = parts[1].strip().lower()
        feats = parts[2]

        # Look for an entailment-like feature
        # Example tokens might include: entailment=Equivalence; or relation=ForwardEntailment
        m = re.search(r"(entailment|relation)=([A-Za-z_]+)", feats)
        if not m:
            # Some dumps include 'Equivalence' among feature tokens without a key
            m2 = re.search(r"\b(Equivalence|ForwardEntailment|ReverseEntailment|Exclusion|Alternation|Independence)\b", feats)
            if not m2:
                return None
            rel = m2.group(1)
        else:
            rel = m.group(2)

        natop = self._relation_to_natop(rel)
        if not natop:
            return None
        return lhs, rhs, natop

    def _load_index(self) -> None:
        if self._loaded:
            return
        if not self.ppdb_path.exists():
            self._loaded = True
            return
        try:
            with gzip.open(self.ppdb_path, "rt", encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f):
                    if self.max_lines and i >= self.max_lines:
                        break
                    parsed = self._parse_line(line)
                    if parsed:
                        lhs, rhs, natop = parsed
                        self._index[(lhs, rhs)] = natop
        except Exception:
            # Fail silently; we'll just have an empty index
            pass
        self._loaded = True

    def lookup(self, lhs: str, rhs: str) -> Optional[str]:
        self._load_index()
        if not lhs or not rhs:
            return None
        lhs_n = lhs.lower().strip()
        rhs_n = rhs.lower().strip()
        return self._index.get((lhs_n, rhs_n))


# Simple module-level cache
_ppdb_cache: Optional[PPDBLookup] = None


def get_ppdb_lookup(ppdb_path: Optional[str] = None, max_lines: int = 500000) -> PPDBLookup:
    global _ppdb_cache
    if _ppdb_cache is None:
        _ppdb_cache = PPDBLookup(ppdb_path=ppdb_path, max_lines=max_lines)
    return _ppdb_cache


