"""PDF -> clean text blocks in human reading order.

Handles what goes wrong in textbook PDFs like Sound.pdf: two columns, bold text
printed several times, running headers/footers, repeated pages, and exercise
questions mixed in with the explanations.
"""
import re

import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|Q|OUND|C hapter|Activity _*\s*[\d.]*|[•\-–]|\([a-z]\))$")
HEADING = re.compile(r"^\d{1,2}\.\d{1,2}(\.\d{1,2})?\s+[A-Z][A-Za-z].{1,80}$")
CAPTION = re.compile(r"^Fig\.?\s*\d+\.\d+\s*:")
SUMMARY = re.compile(r"^What you have learnt$", re.I)
QUESTIONS = re.compile(r"^Q?uestions?$")  # the big 'Q' is a separate drawing in the PDF


def _clean_lines(raw: str) -> list[str]:
    out = []
    for line in raw.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line or NOISE.match(line) or (out and line == out[-1]):
            continue
        if out and line.startswith(out[-1]) and out[-1].endswith(":"):
            out.pop()  # 'Fig. 11.7:' overprinted before 'Fig. 11.7: Low pitch sound...'
        out.append(line)
    return out


def _reading_order(blocks: list, width: float) -> list:
    """Left column, then right column. A full-width block splits the page into bands."""
    mid = width / 2
    bands, columns = [], ([], [])
    for b in sorted(blocks, key=lambda b: (round(b[1]), b[0])):
        if (b[0] < mid - 60 and b[2] > mid + 60) or SUMMARY.match(" ".join(b[4].split())):
            bands += columns[0] + columns[1] + [b]
            columns = ([], [])
        else:
            columns[0 if (b[0] + b[2]) / 2 < mid else 1].append(b)
    return bands + columns[0] + columns[1]


def _union(a: list, b: list) -> list:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _is_running_header(b, height: float) -> bool:
    text = " ".join(b[4].split())
    near_edge = b[1] < height * 0.05 or b[1] > height * 0.89
    return near_edge and len(text) < 40 and bool(re.search(r"\d", text)) and not text.startswith("Fig")


def extract_blocks(pdf_path: str) -> tuple[list[dict], int]:
    """Return ([{page, kind, text, box}], page_count). kind is 'text', 'heading' or 'exercise'.

    box is the position on the page as fractions of its size, used to highlight sources.

    Raises ValueError with a user-friendly message for unreadable or scanned PDFs.
    """
    try:
        doc = pymupdf.open(pdf_path, filetype="pdf")
    except Exception:
        raise ValueError("This PDF is damaged and can't be opened.")
    with doc:
        if doc.needs_pass:
            raise ValueError("This PDF is password-protected.")
        out, captions, seen_pages, in_exercises = [], [], set(), False
        for number, page in enumerate(doc, start=1):
            raw = page.get_text("blocks")
            fingerprint = "".join(b[4] for b in raw if b[6] == 0)
            if fingerprint in seen_pages:  # Sound.pdf contains the same page twice (10 and 11)
                continue
            seen_pages.add(fingerprint)
            blocks = [b for b in raw if b[6] == 0 and not _is_running_header(b, page.rect.height)]
            w, h = page.rect.width, page.rect.height
            next_is_question = False
            caption_bottom = None
            for b in _reading_order(blocks, page.rect.width):
                lines = _clean_lines(b[4])
                if not lines:
                    continue
                text = " ".join(lines)
                box = [round(b[0] / w, 4), round(b[1] / h, 4), round(b[2] / w, 4), round(b[3] / h, 4)]
                if captions and caption_bottom and 0 <= b[1] - caption_bottom < 6 and b[3] - b[1] < 14:
                    captions[-1]["text"] += " " + text  # second line of a figure caption
                    captions[-1]["box"] = _union(captions[-1]["box"], box)
                    caption_bottom = None
                    continue
                caption_bottom = None
                if CAPTION.match(text):
                    # Hold captions back so they don't cut a sentence that flows around the figure.
                    captions.append({"page": number, "kind": "text", "text": text, "box": box})
                    caption_bottom = None if text.endswith(".") else b[3]
                    continue
                if QUESTIONS.match(text):
                    next_is_question = True
                elif text == "Exercises":
                    in_exercises = True
                elif HEADING.match(text) or SUMMARY.match(text):
                    out += captions
                    captions = []
                    out.append({"page": number, "kind": "heading", "text": text})
                    in_exercises = False
                elif out and out[-1]["kind"] == "heading" and text.isupper() and len(text) < 40:
                    out[-1]["text"] += " " + text  # heading that wraps onto a second line
                else:
                    kind = "exercise" if in_exercises or next_is_question else "text"
                    next_is_question = False
                    out.append({"page": number, "kind": kind, "text": text, "box": box})
                    if text[-1] in ".?!":
                        out += captions
                        captions = []
        out += captions
        page_count = doc.page_count
    if sum(len(b["text"]) for b in out) < 200:
        raise ValueError("No readable text found. This looks like a scanned PDF, which isn't supported.")
    return out, page_count


def practice_questions(blocks: list[dict]) -> list[dict]:
    """The chapter's own end-of-section questions as [{page, text}].

    Numerical problems are left out: small language models are unreliable at arithmetic.
    """
    out = []
    for b in blocks:
        if b["kind"] != "exercise":
            continue
        for q in re.split(r"(?:^|\s)\d{1,2}\.\s+(?=[A-Z])", b["text"]):
            q = q.strip()
            numerical = re.search(r"\d+(\.\d+)?\s*(s|m|cm|km|k?Hz|%|m s)\b|[Cc]alculate", q)
            if 15 < len(q) < 220 and q[0].isupper() and q[-1] in ".?" and not numerical:
                out.append({"page": b["page"], "text": q})
    return out
