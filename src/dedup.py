"""Near-duplicate detection (filter F5) via MinHash over word shingles.

Each document is reduced to a small MinHash signature; documents sharing a
signature bucket are treated as near-duplicates and all but the first are
dropped. This catches exact copies and heavily-overlapping documents without an
O(n^2) pairwise comparison — the standard approach in large-corpus dedup.
"""

from __future__ import annotations

import hashlib

_MASK = (1 << 32) - 1


def _stable_hash(s: str) -> int:
    """Deterministic 32-bit hash.

    Python's built-in ``hash()`` on strings is salted per interpreter run
    (PYTHONHASHSEED), which would make MinHash signatures — and therefore the
    whole dedup result — non-reproducible. hashlib is stable across runs.
    """
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "big")
# A few fixed (a, b) pairs define independent hash permutations h(x)=a*x+b.
_PERMS = [(2654435761, 40503), (2246822519, 3266489917),
          (3266489917, 668265263), (374761393, 2654435761)]
_SHINGLE = 5   # words per shingle


def _shingles(text: str):
    toks = text.split()
    if len(toks) < _SHINGLE:
        return {" ".join(toks)}
    return {" ".join(toks[i:i + _SHINGLE]) for i in range(len(toks) - _SHINGLE + 1)}


def signature(text: str) -> tuple:
    sig = []
    hashes = [_stable_hash(s) & _MASK for s in _shingles(text)]
    if not hashes:
        return (0,) * len(_PERMS)
    for a, b in _PERMS:
        sig.append(min(((a * h + b) & _MASK) for h in hashes))
    return tuple(sig)


def find_duplicates(docs) -> set[str]:
    """Return the ids of documents that are near-duplicates of an earlier one."""
    seen: dict[tuple, str] = {}
    dup_ids: set[str] = set()
    for d in docs:
        sig = signature(d.text)
        if sig in seen:
            dup_ids.add(d.id)
        else:
            seen[sig] = d.id
    return dup_ids
