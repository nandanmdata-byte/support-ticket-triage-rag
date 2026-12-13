"""To preprocess upcoming subject and body to a clean formatted text for embedding"""

from typing import Iterable


def build_text(
    subject: str | None = "",
    body: str | None = "",
    require_non_empty: bool = False,
  ) -> str:
    """Clean and combine ticket subject and body identically to Notebook 02."""
    
    clean_subject = str(subject).strip() if subject is not None else ""
    clean_body = str(body).strip() if body is not None else ""

    text = f"{clean_subject} {clean_body}".strip()
    text = text.replace("\\n", " ").replace("\n", " ")
    text = " ".join(text.lower().split())

    if require_non_empty and not text:
        raise ValueError("Incoming ticket must contain at least a non-empty subject or body.")

    return text


def build_texts(subjects: Iterable[str | None], bodies: Iterable[str | None]) -> list[str]:
    """Batch helper for preprocessing multiple tickets in notebooks or offline scripts."""

    return [build_text(subj, bod, require_non_empty=False) for subj, bod in zip(subjects, bodies)]
