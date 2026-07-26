"""Data-mixture recipes and their proxy evaluation.

We do not train a model. Instead each recipe samples a fixed token budget from
the corpus under a different strategy, and is scored on proxy objectives that a
data-mixture decision actually turns on:

  * mix_kl           -- KL(sampled domain mix || target mix); lower = better aligned
  * mean_quality     -- token-weighted mean of the heuristic quality score
  * high_tier_frac   -- share of sampled tokens from high-quality documents
  * diversity        -- distinct MinHash signatures / draws (non-redundancy)

These are transparent surrogates for "was this a good pretraining mixture?",
not a claim about downstream loss.
"""

from __future__ import annotations

import math
import random

from .schema import DOMAINS, TARGET_MIX
from . import dedup

TOKEN_BUDGET = 300_000


def _tokens(doc) -> int:
    return max(1, doc.signals.get("n_tokens", len(doc.text.split())))


def _sample_to_budget(rng, pool, weights, budget=TOKEN_BUDGET):
    """Sample docs (with replacement) by ``weights`` until the token budget."""
    total, out = 0, []
    idx = list(range(len(pool)))
    while total < budget and pool:
        j = rng.choices(idx, weights=weights, k=1)[0]
        d = pool[j]
        out.append(d)
        total += _tokens(d)
    return out


# --- recipes: each returns a sampled list of docs ---------------------------
def recipe_raw_uniform(rng, raw, kept):
    return _sample_to_budget(rng, raw, [1] * len(raw))


def recipe_cleaned(rng, raw, kept):
    return _sample_to_budget(rng, kept, [1] * len(kept))


def recipe_quality_weighted(rng, raw, kept):
    w = [max(0.01, d.quality) for d in kept]
    return _sample_to_budget(rng, kept, w)


def _domain_token_totals(kept):
    tot = {d: 0 for d in DOMAINS}
    for d in kept:
        tot[d.domain] += _tokens(d)
    return tot


def recipe_domain_target(rng, raw, kept):
    # Weight by target / domain-token-total so the sampled *token* mix matches
    # TARGET_MIX (KL is measured on token share, so this is the right basis).
    tot = _domain_token_totals(kept)
    w = [TARGET_MIX[d.domain] / tot[d.domain] if tot[d.domain] else 0 for d in kept]
    return _sample_to_budget(rng, kept, w)


def recipe_domain_target_quality(rng, raw, kept):
    tot = _domain_token_totals(kept)
    w = [(TARGET_MIX[d.domain] / tot[d.domain] if tot[d.domain] else 0)
         * max(0.01, d.quality) for d in kept]
    return _sample_to_budget(rng, kept, w)


RECIPES = {
    "raw_uniform": recipe_raw_uniform,
    "cleaned": recipe_cleaned,
    "quality_weighted": recipe_quality_weighted,
    "domain_target": recipe_domain_target,
    "domain_target_quality": recipe_domain_target_quality,
}


def _kl(p: dict, q: dict) -> float:
    total = 0.0
    for k in q:
        pk = p.get(k, 0.0)
        if pk > 0:
            total += pk * math.log(pk / q[k])
    return total


def evaluate(sample) -> dict:
    tok = {d: 0 for d in DOMAINS}
    total_tok = 0
    qsum = 0.0
    high_tok = 0
    sigs = set()
    for d in sample:
        n = _tokens(d)
        tok[d.domain] += n
        total_tok += n
        qsum += d.quality * n
        if d.tier == "high":
            high_tok += n
        sigs.add(dedup.signature(d.text))

    mix = {d: (tok[d] / total_tok if total_tok else 0.0) for d in DOMAINS}
    return {
        "total_tokens": total_tok,
        "domain_mix": {d: round(mix[d], 4) for d in DOMAINS},
        "mix_kl": round(_kl(mix, TARGET_MIX), 4),
        "mean_quality": round(qsum / total_tok, 4) if total_tok else 0.0,
        "high_tier_frac": round(high_tok / total_tok, 4) if total_tok else 0.0,
        "diversity": round(len(sigs) / len(sample), 4) if sample else 0.0,
    }
