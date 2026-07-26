"""Document signals and the heuristic quality filters F1-F4, F6.

The signals are the same kind of surface statistics production pretraining
pipelines (C4, Gopher, RefinedWeb) compute per document; the thresholds are the
knobs. Token counting is a word-level proxy for a BPE tokenizer.
"""

from __future__ import annotations

from collections import Counter

_SYMBOLS = set("#@$%^&*<>{}[]|\\/~`")
_STOPWORDS = {"the", "a", "an", "of", "and", "to", "in", "that", "is", "for",
              "with", "as", "on", "it", "this", "are", "be", "by", "or", "from"}
_VOWELS = set("aeiou")
_BOILERPLATE = ["click here", "subscribe now", "buy the best", "deal today", "sign up"]

# Filter thresholds.
MIN_TOKENS, MAX_TOKENS = 15, 2000
MAX_DUP_LINE_FRAC = 0.30
MAX_TOP_BIGRAM_FRAC = 0.18
MAX_SYMBOL_RATIO = 0.15
MAX_GIBBERISH_RATIO = 0.25
MIN_QUALITY = 0.40


def compute_signals(text: str) -> dict:
    tokens = text.split()
    n = len(tokens)
    lower = [t.lower() for t in tokens]
    lines = [ln for ln in text.splitlines() if ln.strip()]

    dup_line_frac = 0.0
    if len(lines) > 1:
        dup_line_frac = 1 - len(set(lines)) / len(lines)

    symbol_chars = sum(1 for c in text if c in _SYMBOLS)
    symbol_ratio = symbol_chars / len(text) if text else 0.0

    alpha_tokens = [t for t in lower if t.isalpha()]
    gib = [t for t in alpha_tokens if len(t) >= 6 and not (set(t) & _VOWELS)]
    gibberish_ratio = len(gib) / len(alpha_tokens) if alpha_tokens else 0.0

    stop = sum(1 for t in lower if t in _STOPWORDS)
    stopword_ratio = stop / n if n else 0.0
    unique_token_ratio = len(set(lower)) / n if n else 0.0

    bigrams = list(zip(lower, lower[1:]))
    top_bigram_frac = (max(Counter(bigrams).values()) / len(bigrams)) if bigrams else 0.0

    low = text.lower()
    boilerplate_hits = sum(low.count(p) for p in _BOILERPLATE)

    return {
        "n_tokens": n,
        "dup_line_frac": round(dup_line_frac, 4),
        "symbol_ratio": round(symbol_ratio, 4),
        "gibberish_ratio": round(gibberish_ratio, 4),
        "stopword_ratio": round(stopword_ratio, 4),
        "unique_token_ratio": round(unique_token_ratio, 4),
        "top_bigram_frac": round(top_bigram_frac, 4),
        "boilerplate_hits": boilerplate_hits,
    }


def quality_score(sig: dict) -> float:
    """Heuristic composite in [0, 1]: diversity, non-repetition, no boilerplate."""
    score = (0.5 * sig["unique_token_ratio"]
             + 0.3 * (1 - sig["top_bigram_frac"])
             + 0.2 * (1 - min(1.0, sig["boilerplate_hits"] / 3)))
    return round(max(0.0, min(1.0, score)), 4)


# --- individual filters: return None to pass, else this filter's id ---------
def f1_length(sig) -> bool:
    return MIN_TOKENS <= sig["n_tokens"] <= MAX_TOKENS


def f2_repetition(sig) -> bool:
    return sig["dup_line_frac"] <= MAX_DUP_LINE_FRAC and sig["top_bigram_frac"] <= MAX_TOP_BIGRAM_FRAC


def f3_symbol(sig) -> bool:
    return sig["symbol_ratio"] <= MAX_SYMBOL_RATIO


def f4_gibberish(sig) -> bool:
    return sig["gibberish_ratio"] <= MAX_GIBBERISH_RATIO


def f6_quality(sig) -> bool:
    return quality_score(sig) >= MIN_QUALITY
