"""Find readable passages and captioned figures on the actual retrieved pages."""
import re
from difflib import SequenceMatcher
from functools import lru_cache

import pymupdf

from . import extract, store

CAPTION = re.compile(r"^(?:Fig(?:ure)?\.?)\s*(\d+(?:\.\d+)*)\s*[:.–-]\s*(.+)", re.I)
COMMON = set("what where which does that this from with these have about sound sounds explain show figure chapter using when example more simply".split())


def terms(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in COMMON}


@lru_cache(maxsize=128)
def page_blocks(topic_id, number):
    with pymupdf.open(store.pdf_path(topic_id)) as doc:
        page = doc[number - 1]
        w, h = page.rect.width, page.rect.height
        blocks = []
        for x, y, r, b, raw, _, kind in page.get_text("blocks"):
            if kind:
                continue
            text = " ".join(extract._clean_lines(raw))
            if text:
                blocks.append((text, (x/w, y/h, r/w, b/h)))
        return blocks


def figure_rect(blocks, box):
    # A caption sits below the artwork. Stop at the preceding paragraph
    # in the same column, ignoring short labels inside the drawing.
    x, y, r, _ = box
    left, right = (0.04, .96) if x < .46 and r > .54 else (
        (.04, .505) if (x+r)/2 < .5 else (.495, .96))
    top = max(.035, y - .41)
    for text, (a, _, c, bottom) in blocks:
        if left < (a+c)/2 < right and bottom <= y and (len(text) > 65 or CAPTION.match(text)):
            top = max(top, bottom)
    if y - top > .055:
        return left, top, right, y - .002


def find(topic_id, sources, question, answer):
    """Use retrieved passage coordinates, never a client-supplied crop."""
    query, reply = terms(question), terms(answer)
    passages, figures = [], []
    pages = dict.fromkeys(p for s in sources for p in s["pages"])
    for page in pages:
        blocks = page_blocks(topic_id, page)
        for i, (text, box) in enumerate(blocks):
            caption = CAPTION.match(text)
            if caption:
                words = terms(caption[2])
                # Allow a small spelling mistake in a long term, e.g. stehoscope.
                matches = {w for w in words if w in query or (len(w) >= 7 and any(
                    SequenceMatcher(None, w, q).ratio() >= .86 for q in query))}
                rect = figure_rect(blocks, box)
                if rect and matches and (matches & reply or matches & query):
                    score = len(matches) + len(words & reply) / max(1, len(words))
                    figures.append((score, {
                        "id": f"pdf-{page}-{i}", "title": f"Fig. {caption[1]} · Page {page}",
                        "description": caption[2], "page": page,
                        "url": f"/topics/{topic_id}/figures/{page}/{i}"}))
                continue
            if len(text) < 35:
                continue
            source = next((s for s in sources if any(
                b[0] == page and all(abs(v-u) < .001 for v, u in zip(box, b[1:]))
                for b in s.get("boxes", []))), None)
            if not source:
                continue
            words = terms(text)
            score = 3 * len(words & query) + len(words & reply)
            if score and words & reply:
                passages.append((score, {**source, "pages": [page], "boxes": [[page, *box]],
                                         "text": re.sub(r"^\d+\.\s+", "", text)}))
    passages.sort(key=lambda pair: -pair[0])
    best = [s for score, s in passages[:2] if score >= .65 * passages[0][0]]
    image = max(figures, key=lambda pair: pair[0])[1] if figures else None
    return best, image


def render(topic_id, page, index):
    blocks = page_blocks(topic_id, page)
    if not 0 <= index < len(blocks) or not CAPTION.match(blocks[index][0]):
        return None
    rect = figure_rect(blocks, blocks[index][1])
    if not rect:
        return None
    with pymupdf.open(store.pdf_path(topic_id)) as doc:
        sheet = doc[page - 1]
        clip = pymupdf.Rect(rect) * pymupdf.Rect(0, 0, 1, 1).torect(sheet.rect)
        return sheet.get_pixmap(clip=clip, dpi=220).tobytes("png")


def definition(question, passages, image):
    """Prefer the book's own concise definition when it names the pictured object."""
    if not passages or not image or not image.get("page") or not re.match(
            r"^(what (?:is|are)|define)\b", question, re.I):
        return None
    text = passages[0]["text"]
    subject = image["description"].strip(" .")
    if len(text) > 480 or not re.match(
            rf"^(?:An? |The )?{re.escape(subject)} (?:is|are) ", text, re.I):
        return None
    return re.sub(r",? as shown in Fig\.?\s*\d+(?:\.\d+)*", "", text, flags=re.I)
