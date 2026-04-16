"""
Text utility functions.
"""

import re
import hashlib
from typing import Optional


def normalize_text(text: str) -> str:
    """Normalize text: strip, collapse whitespace, fix encoding issues."""
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'["""]', '"', text)
    text = re.sub(r"[''']", "'", text)
    text = re.sub(r'—', ' — ', text)
    text = re.sub(r'–', ' – ', text)
    return text


def text_hash(text: str) -> str:
    """Generate a hash key for caching."""
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()[:16]


def count_syllables(word: str) -> int:
    """
    Estimate syllable count for a word (English).
    Uses a heuristic approach.
    """
    word = word.lower().strip(".,!?;:'\"()-")
    if not word:
        return 0

    vowels = "aeiouy"
    count = 0
    prev_vowel = False

    for i, char in enumerate(word):
        is_vowel = char in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel

    # Adjust for silent 'e'
    if word.endswith('e') and count > 1:
        count -= 1

    # Adjust for -le ending
    if word.endswith('le') and len(word) > 2 and word[-3] not in vowels:
        count += 1

    return max(count, 1)


def sentence_count(text: str) -> int:
    """Count sentences in text."""
    return len(re.split(r'[.!?]+', text.strip())) - 1 or 1


def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Truncate text to max length."""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)].rsplit(' ', 1)[0] + suffix
