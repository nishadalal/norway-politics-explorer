import json
import os
from dataclasses import dataclass
from typing import List, Dict


import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


@dataclass
class Retrieved:
    text: str
    meta: Dict


class Translator:
    def __init__(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def no_to_en(self, text: str) -> str:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        outputs = self.model.generate(**inputs, max_new_tokens=256)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)


class Retriever:
    def __init__(self, index_dir: str, emb_model_name: str):
        self.index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
        with open(os.path.join(index_dir, "meta.json"), "r", encoding="utf-8") as f:
            blob = json.load(f)
            self.texts = blob["texts"]
            self.meta = blob["meta"]
            self.emb_model = SentenceTransformer(emb_model_name)

    def search(self, query: str, k: int = 5) -> List[Retrieved]:
        q = self.emb_model.encode([query], normalize_embeddings=True)
        D, I = self.index.search(np.array(q).astype("float32"), k)
        return [Retrieved(self.texts[i], self.meta[i]) for i in I[0] if i >= 0]


NEUTRALITY_NOTICE = (
"This tool provides neutral summaries from official sources. It does not rank, recommend, or endorse parties or candidates."
)


# Very simple LLM summarizer stub; replace with your preferred model/API
class Summarizer:
    def __init__(self):
        pass


    def summarize(self, query: str, retrieved: List[Retrieved], translator: Translator) -> Dict:
    # Build a naive extractive summary with quotes (safe baseline without external API)
        quotes_no = []
        citations = []
        for r in retrieved:
            snippet = r.text[:500]
            quotes_no.append(snippet)
            citations.append({
                "party": r.meta.get("party"),
                "date": r.meta.get("date"),
                "url": r.meta.get("url"),
                "title": f"{r.meta.get('party','')} programme"
            })
        answer_no = "\n\n".join([f"• \"{q}\" — utdrag: {qno}" for qno in quotes_no])
        answer_en = translator.no_to_en(answer_no)
        return {"answer_en": answer_en, "answer_no": answer_no, "citations": citations}