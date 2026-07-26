"""Synthesise a mock pretraining corpus across five domains, with defects.

Deterministic for a fixed seed. Clean documents are generated first, then a
controlled fraction is replaced/corrupted with the specific defects the six
quality filters are meant to catch (too short, repetitive, symbol-spam,
gibberish, near-duplicate, boilerplate low-quality). The filters never read a
'defective' flag — they rediscover every problem from the text alone.

The corpus is synthetic and illustrative; a real run would ingest web/code
crawls and use a BPE tokenizer instead of the word-level proxy used here.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .schema import Doc, DOMAINS

# Domain mixture of the RAW corpus (before cleaning). Deliberately uneven and
# different from the target, so the recipe stage has something to correct.
RAW_MIX = {"code": 0.24, "math": 0.14, "reasoning": 0.18, "long_qa": 0.16, "knowledge": 0.28}

DEFECT_RATE = 0.18   # fraction of documents generated as defective
# Split of the defect budget across the six failure modes.
DEFECT_SPLIT = {
    "short": 0.16, "repetition": 0.18, "symbol": 0.16,
    "gibberish": 0.16, "duplicate": 0.18, "boilerplate": 0.16,
}

# --- word pools for clean text ---------------------------------------------
_NOUNS = ["engine", "market", "protein", "current", "signal", "climate", "vector",
          "policy", "reaction", "network", "particle", "harvest", "circuit", "galaxy"]
_ADJS = ["stable", "rapid", "dense", "linear", "hidden", "robust", "ancient",
         "thermal", "digital", "renewable", "abstract", "modular"]
_VERBS = ["increases", "reduces", "drives", "connects", "balances", "explains",
          "measures", "predicts", "transforms", "absorbs"]
_STOP = ["the", "a", "of", "and", "to", "in", "that", "is", "for", "with", "as", "on"]
_SUBJECTS = ["A photon", "The algorithm", "Each cell", "The economy", "This alloy",
             "A neuron", "The compiler", "Gravity", "The dataset", "An enzyme"]


def _sentence(rng):
    return (f"{rng.choice(_STOP).capitalize()} {rng.choice(_ADJS)} {rng.choice(_NOUNS)} "
            f"{rng.choice(_VERBS)} {rng.choice(_STOP)} {rng.choice(_ADJS)} "
            f"{rng.choice(_NOUNS)}.")


def _clean_text(rng, domain) -> str:
    if domain == "code":
        lines = ["# module generated for demonstration"]
        for i in range(rng.randint(4, 12)):
            k = rng.randint(1, 9)
            lines.append(f"def f_{rng.randint(0,9999)}(x):")
            lines.append(f"    y = x * {k} + {rng.randint(0,9)}  # scale and shift")
            lines.append(f"    return y  # {rng.choice(_NOUNS)}")
        return "\n".join(lines)
    if domain == "math":
        parts = []
        for _ in range(rng.randint(4, 10)):
            a, b = rng.randint(1, 40), rng.randint(1, 40)
            parts.append(f"Compute {a} + {b} = {a+b}. Since both are integers, "
                         f"the sum {a+b} is exact and {rng.choice(_ADJS)}.")
        return " ".join(parts)
    if domain == "reasoning":
        parts = []
        for _ in range(rng.randint(3, 8)):
            p, q = rng.choice(_NOUNS), rng.choice(_ADJS)
            parts.append(f"If a {p} is {q}, then it {rng.choice(_VERBS)} the outcome. "
                         f"This {p} is {q}, so the outcome follows.")
        return " ".join(parts)
    if domain == "long_qa":
        parts = []
        for _ in range(rng.randint(2, 5)):
            subj = rng.choice(_SUBJECTS)
            q = f"Question: How does {subj.lower()} affect a {rng.choice(_NOUNS)}?"
            a = "Answer: " + " ".join(_sentence(rng) for _ in range(rng.randint(3, 6)))
            parts.append(q + " " + a)
        return " ".join(parts)
    # knowledge
    return " ".join(f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} {rng.choice(_STOP)} "
                    f"{rng.choice(_ADJS)} {rng.choice(_NOUNS)}." for _ in range(rng.randint(5, 14)))


# --- defect makers ----------------------------------------------------------
def _make_defect(rng, domain, kind) -> str:
    if kind == "short":
        return f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)}."          # < 15 tokens
    if kind == "repetition":
        line = f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} the {rng.choice(_NOUNS)}."
        return "\n".join([line] * rng.randint(12, 30))                    # duplicated lines
    if kind == "symbol":
        base = _clean_text(rng, domain)
        junk = "".join(rng.choice("#@$%^&*<>{}[]|\\/~`") for _ in range(rng.randint(80, 200)))
        return base[:100] + " " + junk
    if kind == "gibberish":
        toks = ["".join(rng.choice("bcdfghjklmnpqrstvwxz") for _ in range(rng.randint(6, 12)))
                for _ in range(rng.randint(40, 90))]
        return " ".join(toks)                                            # no vowels, no stopwords
    if kind == "boilerplate":
        promo = "Click here to subscribe now and buy the best deal today"
        return " ".join([promo] * rng.randint(6, 12))                    # low-diversity boilerplate
    return _clean_text(rng, domain)  # duplicate handled by caller


def generate_corpus(n: int = 5000, seed: int = 42) -> list[Doc]:
    rng = random.Random(seed)
    domains = DOMAINS
    weights = [RAW_MIX[d] for d in domains]
    defect_kinds = list(DEFECT_SPLIT.keys())
    defect_weights = [DEFECT_SPLIT[k] for k in defect_kinds]

    docs: list[Doc] = []
    for i in range(n):
        domain = rng.choices(domains, weights=weights, k=1)[0]
        if rng.random() < DEFECT_RATE:
            kind = rng.choices(defect_kinds, weights=defect_weights, k=1)[0]
            if kind == "duplicate" and docs:
                src = rng.choice(docs)
                docs.append(replace(src, id=f"doc-{i:06d}", domain=src.domain))
                continue
            text = _make_defect(rng, domain, kind)
        else:
            text = _clean_text(rng, domain)
        docs.append(Doc(id=f"doc-{i:06d}", domain=domain, text=text))
    return docs
