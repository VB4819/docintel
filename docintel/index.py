import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .fusion import rrf


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridIndex:
    def __init__(self, chunks, faiss_index, embeddings):
        self.chunks, self.faiss, self.embeddings = chunks, faiss_index, embeddings
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    @classmethod
    def build(cls, chunks, embeddings, out_dir):
        if not chunks:
            raise ValueError("No text found to index")
        vecs = np.asarray(embeddings.embed_documents([c["text"] for c in chunks]), "float32")
        index = faiss.IndexFlatL2(vecs.shape[1])
        index.add(vecs)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(out / "dense.faiss"))
        (out / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
        return cls(chunks, index, embeddings)

    @classmethod
    def load(cls, out_dir, embeddings):
        out = Path(out_dir)
        chunks = json.loads((out / "chunks.json").read_text(encoding="utf-8"))
        return cls(chunks, faiss.read_index(str(out / "dense.faiss")), embeddings)

    def dense(self, query, k):
        q = np.asarray([self.embeddings.embed_query(query)], "float32")
        _, ids = self.faiss.search(q, k)
        return [int(i) for i in ids[0] if i >= 0]

    def sparse(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][:k] if scores[i] > 0]

    def hybrid(self, query, k):
        return rrf([self.dense(query, k), self.sparse(query, k)])[:k]
