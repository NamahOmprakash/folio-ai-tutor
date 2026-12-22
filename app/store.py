"""One folder per uploaded chapter: data/<topicId>/{meta,chunks,images}.json, vectors.npy, chapter.pdf"""
import json
import os
import re
import shutil
import tempfile
from functools import lru_cache

import numpy as np

from . import config as C

TOPIC_ID = re.compile(r"[0-9a-f]{12}")


def _dir(topic_id: str):
    if not TOPIC_ID.fullmatch(topic_id):  # also blocks '../../etc' style ids
        raise ValueError("Invalid topicId")
    return C.DATA_DIR / topic_id


def save(topic_id: str, meta: dict, chunks: list, vectors: np.ndarray, images: list, pdf: bytes) -> None:
    final = _dir(topic_id)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=C.DATA_DIR, prefix="tmp-")
    for name, obj in (("meta", meta), ("chunks", chunks), ("images", images)):
        with open(os.path.join(tmp, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
    np.save(os.path.join(tmp, "vectors.npy"), vectors)
    with open(os.path.join(tmp, "chapter.pdf"), "wb") as f:
        f.write(pdf)
    os.rename(tmp, final)  # a topic is either complete or absent, never half-written


@lru_cache(maxsize=32)
def _read(folder) -> dict:
    def j(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))
    return {"meta": j("meta.json"), "chunks": j("chunks.json"), "images": j("images.json"),
            "vectors": np.load(folder / "vectors.npy")}


def load(topic_id: str) -> dict | None:
    folder = _dir(topic_id)
    return _read(folder) if (folder / "meta.json").exists() else None


def pdf_path(topic_id: str):
    return _dir(topic_id) / "chapter.pdf"


def all_meta() -> list[dict]:
    """Every saved chapter, newest first."""
    out = []
    for f in C.DATA_DIR.glob("*/meta.json"):
        if TOPIC_ID.fullmatch(f.parent.name):
            out.append({"topicId": f.parent.name, **json.loads(f.read_text(encoding="utf-8"))})
    return sorted(out, key=lambda m: m.get("created", 0), reverse=True)


def delete(topic_id: str) -> None:
    shutil.rmtree(_dir(topic_id))
    _read.cache_clear()


def restore_pdf(topic_id: str, meta: dict, chunks: list, pdf: bytes) -> None:
    """Upgrade a matching text-only index in place. Publish metadata last."""
    folder = _dir(topic_id)
    for name, contents in (("chapter.pdf", pdf), ("chunks.json", json.dumps(chunks).encode()),
                           ("meta.json", json.dumps(meta).encode())):
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(contents)
        os.replace(f.name, folder / name)
    _read.cache_clear()
