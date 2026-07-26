"""End-to-end: synthesise corpus -> filter -> dedup -> tier -> recipe ablation.

    python -m src.pipeline --n 5000 --seed 42

Writes the kept corpus and a stats.json. Deterministic for a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from . import generate, dedup, ablation
from . import filters as F
from .schema import DOMAINS, FILTER_IDS, FILTER_LABEL, TARGET_MIX, tier_of

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEPT_PATH = os.path.join(ROOT, "data", "clean_corpus.jsonl")
STATS_PATH = os.path.join(ROOT, "reports", "stats.json")

# Per-document filters, applied in this order; first failure is attributed.
_DOC_FILTERS = [
    ("F1_length", F.f1_length),
    ("F3_symbol", F.f3_symbol),
    ("F4_gibberish", F.f4_gibberish),
    ("F2_repetition", F.f2_repetition),
    ("F6_quality", F.f6_quality),
]


def run(n: int = 5000, seed: int = 42) -> dict:
    docs = generate.generate_corpus(n, seed)

    # 1) signals + quality + tier for every document (needed for the raw baseline)
    for d in docs:
        d.signals = F.compute_signals(d.text)
        d.quality = F.quality_score(d.signals)
        d.tier = tier_of(d.quality)

    # 2) per-document filters (first failing filter wins)
    survivors = []
    for d in docs:
        reason = None
        for fid, fn in _DOC_FILTERS:
            if not fn(d.signals):
                reason = fid
                break
        if reason:
            d.kept = False
            d.reject_filter = reason
        else:
            survivors.append(d)

    # 3) near-duplicate filter (F5) on the survivors
    dup_ids = dedup.find_duplicates(survivors)
    kept = []
    for d in survivors:
        if d.id in dup_ids:
            d.kept = False
            d.reject_filter = "F5_duplicate"
        else:
            kept.append(d)

    # 4) recipe ablation (raw = all docs, kept = cleaned corpus)
    abl = ablation.run_ablation(docs, kept, seed)

    stats = _summarise(n, seed, docs, kept, abl)

    os.makedirs(os.path.dirname(KEPT_PATH), exist_ok=True)
    with open(KEPT_PATH, "w", encoding="utf-8") as fh:
        for d in kept:
            fh.write(d.to_json() + "\n")
    os.makedirs(os.path.dirname(STATS_PATH), exist_ok=True)
    with open(STATS_PATH, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)
    return stats


def _mix(docs) -> dict:
    tok = {d: 0 for d in DOMAINS}
    for d in docs:
        tok[d.domain] += d.signals.get("n_tokens", 0)
    total = sum(tok.values()) or 1
    return {d: round(tok[d] / total, 4) for d in DOMAINS}


def _summarise(n, seed, docs, kept, abl) -> dict:
    reject = Counter(d.reject_filter for d in docs if not d.kept)
    tiers = Counter(d.tier for d in kept)
    return {
        "config": {"n": n, "seed": seed, "token_proxy": "whitespace-word"},
        "counts": {
            "documents": len(docs),
            "kept": len(kept),
            "rejected": len(docs) - len(kept),
            "retention_rate": round(len(kept) / len(docs), 4) if docs else 0.0,
        },
        "reject_by_filter": {fid: reject.get(fid, 0) for fid in FILTER_IDS},
        "filter_labels": FILTER_LABEL,
        "raw_domain_mix": _mix(docs),
        "kept_domain_mix": _mix(kept),
        "target_mix": TARGET_MIX,
        "tier_distribution": {t: tiers.get(t, 0) for t in ("high", "medium", "low")},
        "ablation": abl,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM pretraining data quality + recipe ablation")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    s = run(args.n, args.seed)
    c = s["counts"]
    print(f"documents      : {c['documents']:,}")
    print(f"kept           : {c['kept']:,}  ({c['retention_rate']:.1%} retained)")
    print("reject by filter:")
    for fid, cnt in sorted(s["reject_by_filter"].items(), key=lambda kv: -kv[1]):
        print(f"  {s['filter_labels'][fid]:24s} {cnt}")
    print(f"tiers (kept)   : {s['tier_distribution']}")
    print(f"best recipe    : {s['ablation']['best']}")
    print("recipe ablation (composite, mix_kl, mean_quality, diversity):")
    for r in s["ablation"]["results"]:
        print(f"  {r['recipe']:24s} comp={r['composite']:.3f}  kl={r['mix_kl']:.3f}  "
              f"q={r['mean_quality']:.3f}  div={r['diversity']:.3f}")


if __name__ == "__main__":
    main()
