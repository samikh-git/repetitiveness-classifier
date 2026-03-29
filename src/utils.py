import re
from typing import Callable, Hashable, Iterable

from pydantic import BaseModel

from collections import Counter
import numpy as np

MAX_CHUNK_SIZE = 1/20

class _ProcessedText(BaseModel):
    """Normalized text ready for n-gram tokenization."""

    text: str
    processed: bool = True

def process_text(text: str) -> _ProcessedText:
    """Lowercase the string and remove characters that are not word chars, whitespace, or apostrophe."""
    lowered_text = text.lower()
    unpunctuated_text = re.sub(r"[^\w\s']", "", lowered_text)
    return _ProcessedText(text=unpunctuated_text)

def make_n_gram_tokenizer(n_gram: int) -> Callable[[_ProcessedText], list[str]]:
    """Build a tokenizer that returns overlapping word n-grams from ``processed_text.text``."""

    def tokenize(processed_text: _ProcessedText) -> list[str]:
        """Join each run of ``n_gram`` consecutive words into one chunk (overlapping windows)."""
        words: list[str] = processed_text.text.split()
        chunks: list[str] = []
        for i in range(len(words) - n_gram + 1):
            chunks.append(" ".join(words[i : i + n_gram]))
        return chunks
    return tokenize

def entropy(items: Iterable[Hashable]) -> float:
    """Shannon entropy (bits) of the empirical distribution of ``items``."""
    counts = Counter(items)
    if not counts:
        return 0.0
    freq = np.array(list(counts.values()), dtype=np.float64)
    probs = freq / freq.sum()
    return float(-np.sum(probs * np.log2(probs)))

def entropy_gradient(text: str, n_step: int = 5) -> list[float]:
    """Uses each word n-gram once; tuples avoid ``" ".join`` allocations when counting."""
    processed = process_text(text)
    words = processed.text.split()
    w = len(words)
    max_n = max(1, int(w * MAX_CHUNK_SIZE))

    ent_vec: list[float] = []
    for n in range(1, max_n, n_step):
        if n > w:
            break
        grams = (tuple(words[i : i + n]) for i in range(w - n + 1))
        ent_vec.append(entropy(grams))

    ent_grad: list[float] = []
    for i in range(len(ent_vec) - 1):
        prev = ent_vec[i]
        ent_grad.append((ent_vec[i + 1] - prev) / prev if prev else 0.0)
    return ent_grad

def normalize_gradient(grad: list[float], target_len: int = 20) -> list[float]:
    """ Normalizes the gradient """
    if len(grad) == 0:
        return [0.0] * target_len
    
    x_original = np.linspace(0, 1, len(grad))
    x_target   = np.linspace(0, 1, target_len)
    
    return np.interp(x_target, x_original, grad).tolist()

def processing_pipeline(text: str) -> list[float]:
    """ A processing pipeline """
    grad = entropy_gradient(text)
    return normalize_gradient(grad)

        

