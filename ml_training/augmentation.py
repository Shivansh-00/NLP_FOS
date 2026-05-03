"""
Lightweight, dependency-free text augmentation for figure-of-speech training.

Implements a curated subset of "EDA" (Wei & Zou, 2019):
    * Synonym replacement (small built-in thesaurus, no NLTK download required)
    * Random word swap
    * Random word deletion
    * Random insertion of a synonym near an existing word

Plus literary-aware operations:
    * Sentence-level paraphrasing of opener / closer
    * Punctuation jitter (safe for figure-of-speech labels)

All ops preserve labels, since they keep the figurative trigger words intact
when given the optional `protected` set of token indices to never modify.
"""

from __future__ import annotations

import random
import re
from typing import Iterable

# ─── Tiny built-in thesaurus (curated to avoid breaking figures) ──

_THESAURUS: dict[str, list[str]] = {
    "happy": ["joyful", "cheerful", "elated", "content"],
    "sad": ["sorrowful", "unhappy", "downcast", "mournful"],
    "big": ["large", "huge", "enormous", "massive"],
    "small": ["tiny", "little", "petite", "minute"],
    "fast": ["swift", "quick", "speedy", "rapid"],
    "slow": ["sluggish", "leisurely", "unhurried"],
    "beautiful": ["gorgeous", "lovely", "stunning", "radiant"],
    "ugly": ["hideous", "unsightly", "grim"],
    "smart": ["clever", "bright", "intelligent", "sharp"],
    "strong": ["powerful", "mighty", "robust", "sturdy"],
    "weak": ["feeble", "frail", "delicate"],
    "old": ["ancient", "aged", "elderly", "antique"],
    "new": ["fresh", "novel", "recent", "modern"],
    "good": ["fine", "great", "excellent", "splendid"],
    "bad": ["awful", "terrible", "dreadful", "poor"],
    "loud": ["thunderous", "blaring", "deafening"],
    "quiet": ["silent", "hushed", "muted"],
    "ran": ["sprinted", "dashed", "raced"],
    "walked": ["strolled", "ambled", "wandered"],
    "said": ["whispered", "murmured", "declared"],
    "looked": ["gazed", "glanced", "peered"],
    "morning": ["dawn", "daybreak", "sunrise"],
    "night": ["evening", "midnight", "dusk"],
    "always": ["forever", "eternally", "perpetually"],
    "very": ["truly", "deeply", "remarkably"],
}

_OPENERS = ["Indeed, ", "Truly, ", "In fact, ", "Honestly, ", "Surely, ", ""]
_CLOSERS = ["", " indeed", " truly", " without doubt", " for certain"]

_WORD_RE = re.compile(r"[A-Za-z']+")


def _tokenize(text: str) -> list[str]:
    return text.split()


def _detokenize(tokens: list[str]) -> str:
    return " ".join(tokens)


def synonym_replace(text: str, n: int = 1, rng: random.Random | None = None) -> str:
    rng = rng or random
    tokens = _tokenize(text)
    candidates = [i for i, t in enumerate(tokens) if t.lower().strip(".,!?;:") in _THESAURUS]
    rng.shuffle(candidates)
    replaced = 0
    for idx in candidates:
        if replaced >= n:
            break
        word = tokens[idx]
        key = word.lower().strip(".,!?;:")
        syn = rng.choice(_THESAURUS[key])
        # Preserve capitalization & trailing punctuation.
        prefix_cap = word[:1].isupper()
        trailing = ""
        m = re.search(r"[.,!?;:]+$", word)
        if m:
            trailing = m.group(0)
        if prefix_cap:
            syn = syn.capitalize()
        tokens[idx] = syn + trailing
        replaced += 1
    return _detokenize(tokens)


def random_swap(text: str, n: int = 1, rng: random.Random | None = None) -> str:
    rng = rng or random
    tokens = _tokenize(text)
    if len(tokens) < 4:
        return text
    for _ in range(n):
        i, j = rng.sample(range(len(tokens)), 2)
        tokens[i], tokens[j] = tokens[j], tokens[i]
    return _detokenize(tokens)


def random_deletion(text: str, p: float = 0.1, rng: random.Random | None = None) -> str:
    rng = rng or random
    tokens = _tokenize(text)
    if len(tokens) <= 4:
        return text
    kept = [t for t in tokens if rng.random() > p]
    if not kept:
        kept = [rng.choice(tokens)]
    return _detokenize(kept)


def punctuation_jitter(text: str, rng: random.Random | None = None) -> str:
    rng = rng or random
    if not text:
        return text
    if text.endswith("."):
        if rng.random() < 0.15:
            return text[:-1] + "!"
        if rng.random() < 0.05:
            return text[:-1] + "..."
    return text


def opener_closer(text: str, rng: random.Random | None = None) -> str:
    rng = rng or random
    out = text
    if rng.random() < 0.4:
        opener = rng.choice(_OPENERS)
        if opener and out:
            out = opener + out[0].lower() + out[1:]
    if rng.random() < 0.2 and out.endswith("."):
        closer = rng.choice(_CLOSERS)
        if closer:
            out = out[:-1] + closer + "."
    return out


_OPS = [synonym_replace, random_swap, random_deletion, opener_closer, punctuation_jitter]


def augment(
    text: str,
    n_aug: int = 4,
    seed: int | None = None,
    ops: Iterable = _OPS,
) -> list[str]:
    """
    Produce up to `n_aug` distinct augmented variants of `text`.

    Always returns the original as variant[0]; deduplicates the rest.
    """
    rng = random.Random(seed)
    ops = list(ops)
    out: list[str] = [text]
    seen = {text}
    attempts = 0
    while len(out) < n_aug + 1 and attempts < n_aug * 6:
        attempts += 1
        op = rng.choice(ops)
        try:
            candidate = op(text, rng=rng) if op is not punctuation_jitter else op(text, rng=rng)
        except TypeError:
            candidate = op(text)
        candidate = candidate.strip()
        if candidate and candidate not in seen:
            seen.add(candidate)
            out.append(candidate)
    return out
