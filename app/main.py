"""HTTP API. Interactive docs at /docs."""
import hashlib
import json
import logging
import os
import tempfile
import time
import uuid

import pymupdf

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import chunker, evidence, extract, images, llm, rag, store
from . import config as C

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="AI Tutor", description="Ask questions about a chapter PDF. Answers come only from the chapter.")
app.mount("/static", StaticFiles(directory=C.ROOT / "static"), name="static")
INDEX_VERSION = 2  # raise when extraction or storage changes, so old uploads are re-indexed
images.library()  # fail at startup, not mid-chat, if images.json is wrong


@app.exception_handler(llm.ModelError)
def model_error(_: Request, e: llm.ModelError):
    return JSONResponse(status_code=503, content={"detail": str(e)})


def page_ratio(pdf: bytes) -> float:
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        return round(doc[0].rect.width / doc[0].rect.height, 4)


def is_current(meta: dict) -> bool:
    return meta.get("version") == INDEX_VERSION and meta["embed_model"] == C.EMBED_MODEL


def legacy(meta: dict) -> bool:
    return "version" not in meta and meta.get("embed_model") == C.EMBED_MODEL


def summary(meta: dict) -> dict:
    if legacy(meta):
        return {**meta, "sections": [], "practice": [], "textOnly": True}
    return meta


def get_topic(topic_id: str) -> dict:
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Chapter not found. Please upload the PDF again.")
    if not (is_current(topic["meta"]) or legacy(topic["meta"])):
        raise HTTPException(409, "This chapter was saved by an older version. Please upload it again.")
    return topic


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(C.ROOT / "static" / "index.html")


@app.api_route("/sample.pdf", methods=["GET", "HEAD"], include_in_schema=False)
def sample():
    path = C.ROOT / "sample" / "Sound.pdf"  # not in the repo, see README
    if not path.exists():
        raise HTTPException(404, "The sample chapter is not installed.")
    return FileResponse(path, media_type="application/pdf")


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    """Extract text, create embeddings, save them, return a topicId."""
    name = os.path.basename(file.filename or "")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")
    limit = C.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"The PDF is larger than {C.MAX_PDF_MB} MB.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "That file isn't a real PDF.")
    digest = hashlib.sha256(data).hexdigest()
    for m in store.all_meta():  # the same file again: open the saved copy instantly
        if m.get("sha256") == digest and is_current(m):
            return m
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
    try:
        blocks, page_count = extract.extract_blocks(t.name)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(t.name)

    chunks = chunker.chunk_blocks(blocks)
    if not any(c["kind"] == "text" for c in chunks):
        raise HTTPException(422, "No usable text found in this PDF.")
    # Text-only releases saved neither the PDF nor a file digest. Require an
    # exact match of every indexed passage before reusing an ID and its chats.
    previous = None
    for old in store.all_meta():
        if legacy(old) and (old["name"], old["pages"]) == (name, page_count):
            candidate = store.load(old["topicId"])
            if [c["text"] for c in candidate["chunks"]] == [c["text"] for c in chunks]:
                previous = candidate
                break
    if previous:
        topic_id, topic_images = old["topicId"], previous["images"]
    else:
        vectors = llm.embed_documents([f"{c['section']}: {c['text']}" for c in chunks])
        topic_images = images.for_topic(vectors)
        topic_id = uuid.uuid4().hex[:12]
    meta = {
        "name": name, "pages": page_count, "chunks": len(chunks), "images": len(topic_images),
        "pageRatio": page_ratio(data),
        "sections": [{"title": b["text"].title() if b["text"].isupper() else b["text"], "page": b["page"]}
                     for b in blocks if b["kind"] == "heading"],
        "practice": extract.practice_questions(blocks),
        "created": time.time(), "sha256": digest, "embed_model": C.EMBED_MODEL, "version": INDEX_VERSION,
    }
    if previous:
        store.restore_pdf(topic_id, meta, chunks, data)
    else:
        store.save(topic_id, meta, chunks, vectors, topic_images, data)
    return {"topicId": topic_id, **meta}


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(max_length=500)
    previousQuestion: str | None = Field(default=None, max_length=500)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if len(v.strip()) < 2:
            raise ValueError("Please type a question.")
        return v.strip()


def finish_chat(body: ChatIn, topic: dict, result: dict) -> dict:
    """Attach the image and shape the response."""
    image, passages = None, []
    if result["grounded"]:
        query = rag.standalone(body.question, body.previousQuestion)
        if not legacy(topic["meta"]):
            passages, image = evidence.find(body.topicId, result["sources"], query, result["answer"])
            direct = evidence.definition(body.question, passages, image) if query == body.question else None
            if direct:
                result = {**result, "answer": direct}
        if not image:
            image = images.pick(query, result["answer"], topic["images"])
    log.info("chat top=%.3f grounded=%s image=%s", result["top_score"], result["grounded"], image and image["id"])
    return {"answer": result["answer"], "grounded": result["grounded"], "image": image,
            "sources": result["sources"], "passages": passages, "topScore": round(result["top_score"], 3),
            "debug": {"top_score": round(result["top_score"], 3), "llm_called": result["llm_called"]}}


@app.post("/chat")
def chat(body: ChatIn):
    """Retrieve chunks, generate a grounded answer, attach at most one image."""
    topic = get_topic(body.topicId)
    result = rag.answer(body.question, topic["chunks"], topic["vectors"], body.previousQuestion)
    return finish_chat(body, topic, result)


@app.post("/chat/stream")
def chat_stream(body: ChatIn):
    """Same as /chat, as JSON lines: {"text": "..."} pieces, then {"done": {...}} or {"error": "..."}."""
    topic = get_topic(body.topicId)

    def lines():
        try:
            for part in rag.answer_stream(body.question, topic["chunks"], topic["vectors"], body.previousQuestion):
                if isinstance(part, str):
                    continue  # wait for the final source check
                final = finish_chat(body, topic, part)
                if final["grounded"]:
                    yield json.dumps({"text": final["answer"]}) + "\n"
                yield json.dumps({"done": final}) + "\n"
        except llm.ModelError as e:
            yield json.dumps({"error": str(e)}) + "\n"
    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/images/{topicId}")
def topic_images(topicId: str):
    """Metadata of the diagrams that belong to this chapter."""
    allowed = get_topic(topicId)["images"]
    return [it for it in images.library() if it["id"] in allowed]


@app.get("/topics")
def topics():
    """All saved chapters, newest first."""
    return [summary(m) for m in store.all_meta() if is_current(m) or legacy(m)]


@app.get("/topics/{topicId}")
def topic_info(topicId: str):
    """One saved chapter; lets the page reopen it after a refresh."""
    return {"topicId": topicId, **summary(get_topic(topicId)["meta"])}


@app.delete("/topics/{topicId}", status_code=204)
def delete_topic(topicId: str):
    get_topic(topicId)
    store.delete(topicId)


@app.get("/topics/{topicId}/pages/{number}")
def page_image(topicId: str, number: int):
    """One page of the chapter as a picture, for the reader next to the chat."""
    topic = get_topic(topicId)
    if not 1 <= number <= topic["meta"]["pages"]:
        raise HTTPException(404, "No such page.")
    if legacy(topic["meta"]):
        raise HTTPException(404, "Only extracted text was saved for this chapter.")
    with pymupdf.open(store.pdf_path(topicId)) as doc:
        png = doc[number - 1].get_pixmap(dpi=130).tobytes("png")
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.get("/topics/{topicId}/passages")
def passages(topicId: str):
    return get_topic(topicId)["chunks"]

@app.get("/topics/{topicId}/figures/{page}/{index}")
def figure(topicId: str, page: int, index: int):
    meta = get_topic(topicId)["meta"]
    if legacy(meta) or not 1 <= page <= meta["pages"]:
        raise HTTPException(404, "No such page.")
    png = evidence.render(topicId, page, index)
    if not png:
        raise HTTPException(404, "No such figure.")
    return Response(png, media_type="image/png")


class SavedAnswer(ChatIn):
    chunks: list[str] = Field(max_length=8)
    answer: str = Field(max_length=8000)


@app.post("/evidence")
def saved_evidence(body: SavedAnswer):
    """Attach book evidence to a previously saved chat without regenerating it."""
    topic = get_topic(body.topicId)
    if legacy(topic["meta"]):
        return {"passages": [], "image": None}
    sources = [{"chunk": c["id"], "section": c["section"], "pages": c["pages"], "boxes": c["boxes"]}
               for c in topic["chunks"] if c["id"] in body.chunks]
    passages, image = evidence.find(body.topicId, sources, body.question, body.answer)
    return {"passages": passages, "image": image}
