"""
CDS521 Spam Classification - Data loading and email parsing.
"""
import re
from pathlib import Path


def get_email_body(content: str) -> str:
    """Extract body text from raw email (after headers). Handles encoding errors."""
    if not content or not content.strip():
        return ""
    parts = content.split("\n\n", 1)
    body = parts[-1] if len(parts) > 1 else content
    try:
        body = body.encode("utf-8", errors="replace").decode("utf-8")
    except Exception:
        pass
    body = re.sub(r"\s+", " ", body).strip()
    return body[:50000]


def load_emails_from_dir(dir_path: str, label: int) -> list:
    """Load all emails from a directory. label: 0=ham, 1=spam."""
    samples = []
    path = Path(dir_path)
    if not path.exists():
        return samples
    for f in path.rglob("*"):
        if f.is_file():
            try:
                raw = f.read_text(encoding="utf-8", errors="replace")
                body = get_email_body(raw)
                if body:
                    samples.append((body, label))
            except Exception:
                continue
    return samples


def load_dataset(base_dir: str):
    """Load ham and spam from archive: base_dir/ham/hard_ham, base_dir/spam/spam."""
    base = Path(base_dir)
    ham_dir = base / "ham" / "hard_ham"
    spam_dir = base / "spam" / "spam"
    texts, labels = [], []
    for content, label in load_emails_from_dir(str(ham_dir), 0):
        texts.append(content)
        labels.append(label)
    for content, label in load_emails_from_dir(str(spam_dir), 1):
        texts.append(content)
        labels.append(label)
    return texts, labels
