import argparse

from .config import Settings, get_embeddings, get_llm
from .index import HybridIndex
from .ingest import ingest


def main():
    p = argparse.ArgumentParser(prog="docintel")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").add_argument("folder")
    sub.add_parser("ask").add_argument("question")
    a = p.parse_args()
    s = Settings()
    emb = get_embeddings(s)

    if a.cmd == "ingest":
        chunks = ingest(a.folder)
        HybridIndex.build(chunks, emb, s.index_dir)
        print(f"Indexed {len(chunks)} chunks into {s.index_dir}")
        return

    from .chain import answer
    from .retrieve import build_retriever
    llm = get_llm(s)
    retriever = build_retriever(HybridIndex.load(s.index_dir, emb), llm, s)
    msg, docs, cites = answer(a.question, retriever, llm)
    print(msg.content, "\n\nSources:")
    for n, d in enumerate(docs, 1):
        m = d.metadata
        print(f"[{n}] {m['source']} page={m['page']} row={m['row']} "
              f"chars={m['start_char']}-{m['end_char']}")
    print(f"Verified citations: {sum(ok for *_, ok in cites)}/{len(cites)}")


if __name__ == "__main__":
    main()
