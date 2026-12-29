"""Rank bounded plain-text passages for one question. No disk or network access."""
from collections import Counter
import re
from unicodedata import normalize


def _terms(text):
    return set(re.findall(r"[^\W_]+", normalize("NFKC", text).casefold()))


def retrieve(text, query):
    terms = _terms(query)
    if not terms:
        raise ValueError("Ask for words or numbers from the file.")
    # Overlap covers words split across windows. Offsets refer to normalized text.
    text = " ".join(text.split())
    candidates = []
    frequency = Counter()
    for start in range(0, len(text), 320):
        passage = text[start:start + 400]
        matches = terms & _terms(passage)
        if matches:
            candidates.append((start, matches, passage))
            frequency.update(matches)
    if not candidates:
        raise ValueError("No matching words in this file. Try more specific keywords.")

    def score(row):
        return sum(1 / frequency[word] for word in sorted(row[1]))

    chosen = []
    for offset, _, passage in sorted(candidates, key=score, reverse=True):
        if all(abs(offset - previous) >= 400 for previous, _ in chosen):
            chosen.append((offset, passage))
        if len(chosen) == 2:
            break
    return [{"title": f"File · character {offset + 1}", "snippet": passage}
            for offset, passage in chosen]
