"""Choose chunk size and thresholds from measurements (embeddings only, takes about a minute).

Run: python -m scripts.calibrate sample/Sound.pdf
"""
import json
import re
import sys

from app import chunker, extract, images, llm, rag
from app import config as C

gold = json.loads((C.ROOT / "tests" / "golden.json").read_text(encoding="utf-8"))
inside = [g for g in gold if not g.get("refuse")]
outside = [g for g in gold if g.get("refuse")]
blocks, _ = extract.extract_blocks(sys.argv[1])

print("Chunk-size experiment ('found' = the passage with the answer is in the top K)")
print(f"{'words':>5} {'chunks':>6} {'found@1':>8} {'found@4':>8} {'lowest in':>10} {'highest out':>12} {'gap':>6}")
for size in (80, 140, 250):
    chunks = chunker.chunk_blocks(blocks, target=size)
    vecs = llm.embed_documents([f"{c['section']}: {c['text']}" for c in chunks])

    def found(g, k):
        return any(re.search(g["find"], chunks[i]["text"], re.I) for i, _ in rag.retrieve(g["q"], chunks, vecs, k))

    def top(g):
        return max(s for _, s in rag.retrieve(g["q"], chunks, vecs))
    lo, hi = min(map(top, inside)), max(map(top, outside))
    print(f"{size:>5} {len(chunks):>6} {sum(found(g, 1) for g in inside):>5}/{len(inside)} "
          f"{sum(found(g, 4) for g in inside):>5}/{len(inside)} {lo:>10.3f} {hi:>12.3f} {lo - hi:>6.3f}")
    if size == C.CHUNK_WORDS:
        detail = [(top(g), g) for g in gold]
        missed = [g["q"] for g in inside if not found(g, 4)]
        belongs = (images.vectors() @ vecs.T).max(axis=1)

print(f"\nTop score per question at {C.CHUNK_WORDS} words (MIN_SIM = {C.MIN_SIM})")
for s, g in sorted(detail, key=lambda x: -x[0]):
    print(f"  {s:.3f} {'OUT' if g.get('refuse') else 'in '} {g['q']}")
print("Not found in top 4:", missed or "none")
print("\nImage-to-chapter similarity:", {i["id"]: round(float(s), 3) for i, s in zip(images.library(), belongs)})
