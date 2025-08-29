import argparse
from curses import meta
from email.mime import text
from operator import index
import os
import json
from pyexpat import model
from typing import List, Dict


import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def chunk(text: str, size: int = 900, overlap: int = 150) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i+size]
        chunks.append(" ".join(chunk_words))
        i += size - overlap
    return chunks


def main(in_path: str, out_dir: str, emb_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    os.makedirs(out_dir, exist_ok=True)
    rows = load_jsonl(in_path)
    model = SentenceTransformer(emb_model_name)


    texts, meta = [], []
    for r in rows:
        for c in chunk(r["text"]):
            texts.append(c)
            meta.append({k: r[k] for k in ["party", "url", "source_type", "date"]})


    emb = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(np.array(emb).astype("float32"))


    faiss.write_index(index, os.path.join(out_dir, "faiss.index"))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"texts": texts, "meta": meta}, f, ensure_ascii=False)


    print(f"Indexed {len(texts)} chunks → {out_dir}")




if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_dir", required=True)
    ap.add_argument("--emb_model", dest="emb_model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()
    main(args.in_path, args.out_dir, args.emb_model)