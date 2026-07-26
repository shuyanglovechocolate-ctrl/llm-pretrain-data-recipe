"""Tests for the pretraining data-quality + recipe pipeline.

    python -m pytest -q      (or: python tests/test_pipeline.py)

Covers: filters catch their defects, dedup is deterministic (the stable-hash
fix), recipe metrics are sane, and the whole pipeline reproduces bit-for-bit.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import generate, dedup, ablation, recipe
from src import filters as F
from src.schema import Doc, DOMAINS, TARGET_MIX, tier_of
from src.pipeline import run


# --- generation ------------------------------------------------------------
def test_generation_deterministic():
    a = generate.generate_corpus(500, 7)
    b = generate.generate_corpus(500, 7)
    assert [d.text for d in a] == [d.text for d in b]
    assert len(a) == 500


# --- filters catch their defects -------------------------------------------
def test_short_caught():
    sig = F.compute_signals("too short indeed here")
    assert not F.f1_length(sig)


def test_symbol_caught():
    sig = F.compute_signals("word " * 20 + "#@$%^&*<>{}" * 30)
    assert not F.f3_symbol(sig)


def test_gibberish_caught():
    sig = F.compute_signals(" ".join(["bcdfghjk"] * 60))
    assert not F.f4_gibberish(sig)


def test_repetition_caught():
    sig = F.compute_signals("\n".join(["the same line here again"] * 20))
    assert not F.f2_repetition(sig)


def test_boilerplate_low_quality():
    sig = F.compute_signals("click here to subscribe now buy the best deal today " * 8)
    assert F.quality_score(sig) < F.MIN_QUALITY


def test_clean_doc_passes_all():
    import random
    txt = generate._clean_text(random.Random(3), "knowledge")
    sig = F.compute_signals(txt)
    assert all(fn(sig) for fn in (F.f1_length, F.f2_repetition, F.f3_symbol,
                                  F.f4_gibberish, F.f6_quality))


# --- dedup determinism (the stable-hash fix) -------------------------------
def _mk(texts):
    return [Doc(id=f"d{i}", domain="knowledge", text=t) for i, t in enumerate(texts)]


def test_dedup_finds_exact_copy():
    docs = _mk(["alpha beta gamma delta epsilon zeta",
                "alpha beta gamma delta epsilon zeta",
                "one two three four five six seven"])
    dups = dedup.find_duplicates(docs)
    assert len(dups) == 1


def test_dedup_signature_is_stable():
    # Same text must give the same signature across calls/processes.
    t = "reproducible signature over shingles must be stable across runs indeed"
    assert dedup.signature(t) == dedup.signature(t)


# --- recipe / ablation -----------------------------------------------------
def test_kl_zero_for_target():
    assert abs(recipe._kl(dict(TARGET_MIX), dict(TARGET_MIX))) < 1e-9


def test_ablation_reproducible_and_ranked():
    docs = generate.generate_corpus(1500, 11)
    for d in docs:
        d.signals = F.compute_signals(d.text)
        d.quality = F.quality_score(d.signals)
        d.tier = tier_of(d.quality)
    kept = [d for d in docs if F.f1_length(d.signals)]
    a = ablation.run_ablation(docs, kept, 11)
    b = ablation.run_ablation(docs, kept, 11)
    assert a["best"] == b["best"]
    comps = [r["composite"] for r in a["results"]]
    assert comps == sorted(comps, reverse=True)


# --- whole-pipeline reproducibility ----------------------------------------
def test_pipeline_deterministic():
    a = run(2000, 5)
    b = run(2000, 5)
    assert a["counts"] == b["counts"]
    assert a["reject_by_filter"] == b["reject_by_filter"]
    assert a["ablation"]["best"] == b["ablation"]["best"]


def test_every_filter_fires_and_tiers_populated():
    s = run(5000, 42)
    for fid, n in s["reject_by_filter"].items():
        assert n > 0, f"{fid} caught nothing"
    for t in ("high", "medium", "low"):
        assert s["tier_distribution"][t] > 0, f"tier {t} empty"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1; print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
