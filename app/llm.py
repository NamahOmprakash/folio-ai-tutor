"""The only file that talks to models: embed() and chat()."""
import json
from contextlib import contextmanager

import httpx
import numpy as np

from . import config as C


class ModelError(RuntimeError):
    """The model server is unreachable or returned an error. The API maps it to 503."""


@contextmanager
def _friendly_errors(model: str):
    try:
        yield
    except httpx.TimeoutException:
        raise ModelError("The AI model took too long to respond. Please try again.")
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise ModelError(f"Model '{model}' is not installed. Run: ollama pull {model}")
        raise ModelError(f"The AI model server returned an error ({e.response.status_code}).")
    except httpx.HTTPError:
        raise ModelError("Cannot reach the AI model server. Is Ollama running?")


def _post(url: str, body: dict, timeout: float, headers: dict | None = None) -> dict:
    with _friendly_errors(body["model"]):
        r = httpx.post(url, json=body, timeout=timeout, headers=headers)
        r.raise_for_status()
        return r.json()


def _embed(texts: list[str], batch: int = 16) -> np.ndarray:
    rows = []
    for i in range(0, len(texts), batch):
        out = _post(f"{C.OLLAMA_URL}/api/embed",
                    {"model": C.EMBED_MODEL, "input": texts[i:i + batch]}, timeout=180)
        rows += out["embeddings"]
    m = np.array(rows, dtype="float32")
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    norm[norm == 0] = 1
    return m / norm  # unit length, so a dot product is the cosine similarity


# nomic-embed-text is trained with these prefixes; leaving them out lowers accuracy.
def embed_documents(texts: list[str]) -> np.ndarray:
    return _embed(["search_document: " + t for t in texts])


def embed_queries(texts: list[str]) -> np.ndarray:
    return _embed(["search_query: " + t for t in texts])


def _chat_request(system: str, user: str, stream: bool) -> dict:
    return {"url": f"{C.CHAT_BASE_URL}/chat/completions",
            "headers": {"Authorization": f"Bearer {C.CHAT_API_KEY}"},
            "body": {"model": C.CHAT_MODEL, "temperature": 0.1, "max_tokens": 350, "stream": stream,
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}}


def chat(system: str, user: str) -> str:
    out = _post(timeout=240, **_chat_request(system, user, stream=False))
    return out["choices"][0]["message"]["content"].strip()


def chat_stream(system: str, user: str):
    """Yield the answer piece by piece (OpenAI-style server-sent events)."""
    req = _chat_request(system, user, stream=True)
    with _friendly_errors(C.CHAT_MODEL):
        with httpx.stream("POST", req["url"], json=req["body"], headers=req["headers"], timeout=240) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    choices = json.loads(line[6:]).get("choices")
                    if choices and (piece := choices[0]["delta"].get("content")):
                        yield piece
