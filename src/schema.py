"""Domains, quality-filter ids, the document record, and the target data mix.

Single source of truth shared by the generator, the filters and the recipe
engine so they never disagree on domain names or filter labels.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict

# The five pretraining data directions.
DOMAINS = ["code", "math", "reasoning", "long_qa", "knowledge"]

DOMAIN_LABEL = {
    "code": "Code",
    "math": "Math",
    "reasoning": "Reasoning",
    "long_qa": "Long-form QA",
    "knowledge": "General knowledge",
}

# Six quality filters (a closed set), mirroring standard pretraining cleaning
# heuristics (length / repetition / symbol-ratio / gibberish / dedup / a
# heuristic quality score).
FILTERS = [
    ("F1_length", "Length filter"),
    ("F2_repetition", "Repetition filter"),
    ("F3_symbol", "Symbol-ratio filter"),
    ("F4_gibberish", "Gibberish filter"),
    ("F5_duplicate", "Near-duplicate filter"),
    ("F6_quality", "Quality-score filter"),
]
FILTER_LABEL = dict(FILTERS)
FILTER_IDS = [f for f, _ in FILTERS]

# Target training mixture — the objective the recipes are scored against.
# (A reasoning-leaning model: code + math + reasoning together ~ 55%.)
TARGET_MIX = {
    "code": 0.20,
    "math": 0.15,
    "reasoning": 0.20,
    "long_qa": 0.20,
    "knowledge": 0.25,
}

# Quality tier thresholds on the composite score in [0, 1]. Set within the
# kept-document score range so all three tiers are populated and the tiering
# meaningfully stratifies retained data for down-weighting.
TIER_HIGH = 0.72
TIER_MED = 0.62


@dataclass
class Doc:
    id: str
    domain: str
    text: str
    # filled by the pipeline
    kept: bool = True
    reject_filter: str | None = None
    quality: float = 0.0
    tier: str = ""
    signals: dict = field(default_factory=dict)

    def content_key(self) -> str:
        return hashlib.sha1(self.text.strip().encode("utf-8")).hexdigest()

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def tier_of(score: float) -> str:
    if score >= TIER_HIGH:
        return "high"
    if score >= TIER_MED:
        return "medium"
    return "low"
