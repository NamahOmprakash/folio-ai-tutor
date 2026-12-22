"""Pick at most one diagram per answer, using embedding similarity and keywords together."""
import json
import re
from functools import lru_cache

import numpy as np

from . import config as C
from . import llm

Q_WEIGHT, A_WEIGHT = 0.6, 0.4
KEYWORD_BONUS, MAX_BONUS = 0.03, 0.09


@lru_cache(maxsize=1)
def library() -> list[dict]:
    items = json.loads(C.IMAGES_JSON.read_text(encoding="utf-8"))
    for it in items:
        if not (C.IMAGES_DIR / it["filename"]).exists():
            raise FileNotFoundError(f"images.json lists a missing file: {it['filename']}")
        it["url"] = f"/static/images/{it['filename']}"
    return items


@lru_cache(maxsize=1)
def vectors() -> np.ndarray:
    """Embeddings of title + keywords + description, computed once per server start."""
    return llm.embed_documents([f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in library()])


def for_topic(chunk_vectors: np.ndarray) -> list[str]:
    """Ids of the diagrams that belong to an uploaded chapter (none for an unrelated PDF)."""
    best = (vectors() @ chunk_vectors.T).max(axis=1)
    return [it["id"] for it, s in zip(library(), best) if s >= C.IMG_TOPIC_SIM]


def _mentions(text: str, keywords: list[str]) -> int:
    return sum(bool(re.search(rf"\b{re.escape(k)}s?\b", text, re.I)) for k in keywords)


def scores(question: str, answer: str) -> tuple[np.ndarray, np.ndarray]:
    """(score per image, whether any of its keywords appears in the question or answer)"""
    q, a = llm.embed_queries([question, answer[:500]])
    sim = Q_WEIGHT * (vectors() @ q) + A_WEIGHT * (vectors() @ a)
    # The bonus uses the question only: answers mention many things in passing.
    bonus = [min(_mentions(question, it["keywords"]) * KEYWORD_BONUS, MAX_BONUS) for it in library()]
    evidence = [_mentions(f"{question} {answer}", it["keywords"]) > 0 for it in library()]
    return sim + np.array(bonus), np.array(evidence)


def pick(question: str, answer: str, allowed: list[str]) -> dict | None:
    """Best image that belongs to the chapter, has a keyword match AND scores high enough, or None.

    Similarity alone is not enough: every question about sound is a bit similar to
    every sound diagram, so a general picture would be attached to almost every answer.
    """
    s, evidence = scores(question, answer)
    s = np.where(evidence & np.array([it["id"] in allowed for it in library()]), s, -1)
    j = int(s.argmax())
    return {**library()[j], "score": round(float(s[j]), 3)} if s[j] >= C.IMG_MIN_SIM else None
