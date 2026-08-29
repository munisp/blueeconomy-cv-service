"""Text similarity utilities (Levenshtein) for hull-name and owner-code
matching against AIS/BIC lexicons."""

from __future__ import annotations


def levenshtein(a: str, b: str) -> int:
    """Classic Levenshtein edit distance (insert/delete/substitute, cost 1)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def normalize_vessel_name(name: str) -> str:
    """Normalize a vessel name for comparison: uppercase, collapse whitespace,
    strip punctuation commonly mangled by OCR."""
    import re

    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", name.upper())).strip()


def best_lexicon_match(
    candidate: str, lexicon: list[str], max_distance: int
) -> tuple[str | None, int]:
    """Return (best entry, distance) or (None, best_distance) if nothing is
    within ``max_distance``. Ties return None for the entry (ambiguous)."""
    best_entry: str | None = None
    best_dist = max_distance + 1
    tied = False
    for entry in lexicon:
        dist = levenshtein(candidate, entry)
        if dist < best_dist:
            best_entry, best_dist, tied = entry, dist, False
        elif dist == best_dist and entry != best_entry:
            tied = True
    if best_entry is None or best_dist > max_distance or tied:
        return None, best_dist
    return best_entry, best_dist
