"""Run every recipe and rank them on the proxy objectives."""

from __future__ import annotations

import random

from .recipe import RECIPES, evaluate


def _composite(m: dict) -> float:
    """Higher is better: reward alignment, quality and diversity.

    mix_kl is a divergence (lower better), so it enters negatively. Weights are
    explicit and transparent — they encode the priority 'aligned mixture first,
    then quality, then diversity'.
    """
    return round(1.0 * (1 - min(1.0, m["mix_kl"]))
                 + 0.8 * m["mean_quality"]
                 + 0.5 * m["high_tier_frac"]
                 + 0.4 * m["diversity"], 4)


def run_ablation(raw, kept, seed: int = 42) -> dict:
    results = []
    for name, fn in RECIPES.items():
        rng = random.Random(seed)          # same seed per recipe -> fair comparison
        sample = fn(rng, raw, kept)
        m = evaluate(sample)
        m["recipe"] = name
        m["composite"] = _composite(m)
        results.append(m)
    results.sort(key=lambda r: -r["composite"])
    return {"results": results, "best": results[0]["recipe"]}
