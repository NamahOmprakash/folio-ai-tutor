"""Ask every question in a question file and score answers, refusals and images.

Run: python -m scripts.eval sample/Sound.pdf [tests/golden.json]
"""
import json
import re
import sys
import time

from app import chunker, extract, images, llm, rag
from app import config as C

pdf = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else str(C.ROOT / "tests" / "golden.json")
gold = json.load(open(path, encoding="utf-8"))
blocks, _ = extract.extract_blocks(pdf)
chunks = chunker.chunk_blocks(blocks)
vecs = llm.embed_documents([f"{c['section']}: {c['text']}" for c in chunks])
allowed = images.for_topic(vecs)

n = {"answers": [0, 0], "refusals": [0, 0], "images": [0, 0]}
for g in gold:
    t0 = time.time()
    r = rag.answer(g["q"], chunks, vecs)
    img = images.pick(g["q"], r["answer"], allowed) if r["grounded"] else None
    got = img["id"] if img else None
    if g.get("refuse"):
        ok = not r["grounded"]
        kind = "refusals"
    else:
        # every entry in "words" must appear; 'a|b' means either
        ok = r["grounded"] and all(re.search(w, r["answer"], re.I) for w in g["words"])
        kind = "answers"
    img_ok = got == g.get("image")
    for key, good in ((kind, ok), ("images", img_ok)):
        n[key][0] += good
        n[key][1] += 1
    s = ""
    if r["grounded"]:
        s = " ".join(f"{x:.2f}" for x in images.scores(g["q"], r["answer"])[0])
    print(f"{'ok ' if ok else 'BAD'} {'ok ' if img_ok else 'BAD'} top={r['top_score']:.2f} "
          f"llm={'y' if r['llm_called'] else 'n'} image={got} want={g.get('image')} [{s}] {time.time() - t0:.0f}s\n"
          f"    Q: {g['q']}\n    A: {' '.join(r['answer'].split())}", flush=True)
print("\n" + "  ".join(f"{k}: {a}/{b}" for k, (a, b) in n.items()))
