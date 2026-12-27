"""Measure every CV number. Input: JSONL of {question, answer, evidence}."""
import argparse
import json
import time

import numpy as np

from .chain import answer
from .config import Settings, get_embeddings, get_llm
from .index import HybridIndex
from .retrieve import build_retriever

norm = lambda s: " ".join(s.lower().split())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("questions")
    p.add_argument("--models", nargs="*", default=[], help="models to compare")
    p.add_argument("--prices", nargs="*", default=[],
                   help="model=input_usd,output_usd per 1M tokens")
    a = p.parse_args()
    s = Settings()
    idx = HybridIndex.load(s.index_dir, get_embeddings(s))
    with open(a.questions, encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    mq = build_retriever(idx, get_llm(s), s)

    methods = {
        "dense": lambda q: [idx.chunks[i]["text"] for i in idx.dense(q, s.top_k)],
        "hybrid": lambda q: [idx.chunks[i]["text"] for i in idx.hybrid(q, s.top_k)],
        "multiquery+rrf": lambda q: [d.page_content for d in mq.invoke(q)],
    }
    print(f"{len(qs)} questions, {len(idx.chunks)} chunks")
    for name, fn in methods.items():
        hits = [any(norm(q["evidence"]) in norm(t) for t in fn(q["question"])) for q in qs]
        print(f"recall@{s.top_k} {name}: {np.mean(hits):.3f}")

    vecs = np.asarray([idx.embeddings.embed_query(q["question"]) for q in qs], "float32")
    times = []
    for v in np.tile(vecs, (20, 1)):
        t = time.perf_counter()
        idx.faiss.search(v[None], s.top_k)
        times.append((time.perf_counter() - t) * 1000)
    print(f"FAISS search only p95: {np.percentile(times, 95):.2f} ms")
    times = []
    for q in qs:
        t = time.perf_counter()
        idx.dense(q["question"], s.top_k)
        times.append((time.perf_counter() - t) * 1000)
    print(f"embed + FAISS p95: {np.percentile(times, 95):.2f} ms")

    prices = {m: tuple(map(float, v.split(","))) for m, v in (x.split("=") for x in a.prices)}
    for model in a.models:
        llm = get_llm(s, model)
        correct, tok_in, tok_out = 0, 0, 0
        for q in qs:
            msg, _, _ = answer(q["question"], mq, llm)  # same retriever for all models
            correct += norm(q["answer"]) in norm(msg.content)
            usage = msg.usage_metadata or {}
            tok_in += usage.get("input_tokens", 0)
            tok_out += usage.get("output_tokens", 0)
        line = f"{model}: accuracy {correct / len(qs):.3f}, tokens {tok_in}/{tok_out}"
        if model in prices:
            pi, po = prices[model]
            line += f", answer cost ${(tok_in * pi + tok_out * po) / 1e6:.4f}"
        print(line)


if __name__ == "__main__":
    main()
