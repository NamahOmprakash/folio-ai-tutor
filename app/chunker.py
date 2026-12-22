"""Blocks -> overlapping, sentence-aligned chunks that remember their page and section."""
import re

from . import config as C

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(•])")
ABBREVIATION = re.compile(r"\b(Fig|Eq|Dr|Mr|Mrs|vs|No)\.\s", re.I)


def _words(s: str) -> int:
    return len(s.split())


def _sentences(text: str, limit: int):
    text = ABBREVIATION.sub(lambda m: m.group(0).rstrip() + "\x00", text)
    for s in SENTENCE.split(text):
        words = s.replace("\x00", " ").split()
        for i in range(0, len(words), limit):  # hard-split tables and formula runs
            yield " ".join(words[i:i + limit])


def chunk_blocks(blocks: list[dict], target: int | None = None, overlap: int | None = None) -> list[dict]:
    target = target or C.CHUNK_WORDS
    overlap = C.OVERLAP_WORDS if overlap is None else overlap
    chunks, section = [], "Introduction"
    buf: list[tuple[str, int, tuple]] = []  # (sentence, page, box)
    fresh = 0  # sentences in buf that are not just overlap from the previous chunk

    def flush(kind="text"):
        nonlocal buf, fresh
        if fresh and _words(" ".join(b[0] for b in buf)) >= 8:
            chunks.append({"id": f"c{len(chunks):03d}", "kind": kind, "section": section,
                           "pages": sorted({b[1] for b in buf}), "text": " ".join(b[0] for b in buf),
                           "boxes": [[p, *box] for p, box in dict.fromkeys((b[1], b[2]) for b in buf)]})
        tail, n = [], 0
        for item in reversed(buf):
            if n + _words(item[0]) > overlap:
                break
            n += _words(item[0])
            tail.insert(0, item)
        buf, fresh = tail, 0

    for kinds, label in ((("heading", "text"), "text"), (("heading", "exercise"), "exercise")):
        buf, fresh, section = [], 0, "Introduction"
        for b in blocks:
            if b["kind"] not in kinds:
                continue
            if b["kind"] == "heading":
                flush(label)
                buf, section = [], b["text"].title() if b["text"].isupper() else b["text"]
                continue
            for s in _sentences(b["text"], target):
                if buf and fresh and _words(" ".join(x[0] for x in buf)) + _words(s) > target:
                    flush(label)
                buf.append((s, b["page"], tuple(b["box"])))
                fresh += 1
        flush(label)
    return chunks
