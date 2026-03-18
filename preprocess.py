"""
CDS521 Spam Classification - Text cleaning, stop words, tokenization, sequence padding.
"""
import re
from pathlib import Path

# English stop words (subset of common ones; sklearn-style)
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "this", "but", "they", "have", "had", "what", "when",
    "where", "which", "who", "your", "you", "we", "our", "or", "if", "so",
}

def clean_text(text: str, remove_stop_words: bool = False) -> str:
    """
    Noise cleaning: lowercase, remove special characters (keep letters/digits),
    collapse whitespace. Optionally remove stop words.
    """
    if not text or not text.strip():
        return ""
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    text = text.lower().strip()
    # Remove URLs (optional but helps with spam)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Keep only letters, digits, and single spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if remove_stop_words:
        words = text.split()
        words = [w for w in words if w not in STOP_WORDS and len(w) > 1]
        text = " ".join(words)
    return text[:50000]


def tokenize(text: str) -> list[str]:
    """Tokenize cleaned text into words (for Word2Vec/LSTM)."""
    t = clean_text(text, remove_stop_words=False)
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w]


def texts_to_sequences(tokenized_list: list[list[str]], word2idx: dict, max_len: int):
    """
    Convert list of token lists to padded/truncated integer sequences.
    Returns: (N, max_len) numpy array, padding index = 0.
    """
    import numpy as np
    unk_id = word2idx.get("<UNK>", 0)
    pad_id = 0
    seqs = []
    for tokens in tokenized_list:
        ids = [word2idx.get(w, unk_id) for w in tokens[:max_len]]
        if len(ids) < max_len:
            ids = ids + [pad_id] * (max_len - len(ids))
        seqs.append(ids)
    return np.array(seqs, dtype=np.int64)


def build_vocab(tokenized_corpus: list[list[str]], min_count: int = 2) -> dict:
    """Build word2idx with PAD=0, UNK=1, then vocab words."""
    from collections import Counter
    counter = Counter()
    for tokens in tokenized_corpus:
        counter.update(tokens)
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for w, c in counter.most_common():
        if c >= min_count and w not in word2idx:
            word2idx[w] = len(word2idx)
    return word2idx
