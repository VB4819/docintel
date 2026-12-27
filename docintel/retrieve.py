from typing import Any

from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever

from .fusion import rrf

QUERY_PROMPT = PromptTemplate.from_template(
    "Write exactly 5 different search queries that would find passages answering "
    "the question. Vary the wording and angle. One per line, no numbering.\n"
    "Question: {question}")


class HybridRetriever(BaseRetriever):
    index: Any
    k: int = 20

    def _get_relevant_documents(self, query, *, run_manager=None):
        return [Document(page_content=self.index.chunks[i]["text"],
                         metadata={**self.index.chunks[i]["meta"], "id": i})
                for i in self.index.hybrid(query, self.k)]


class FusedMultiQueryRetriever(MultiQueryRetriever):
    """MultiQueryRetriever that ranks with RRF instead of a plain unique union."""
    top_k: int = 5

    def retrieve_documents(self, queries, run_manager):
        by_id, rankings = {}, []
        for q in queries[:6]:  # 5 sub-queries + the original
            docs = self.retriever.invoke(q)
            by_id.update({d.metadata["id"]: d for d in docs})
            rankings.append([d.metadata["id"] for d in docs])
        return [by_id[i] for i in rrf(rankings)[: self.top_k]]


def build_retriever(index, llm, settings):
    r = FusedMultiQueryRetriever.from_llm(
        retriever=HybridRetriever(index=index, k=settings.fetch_k),
        llm=llm, prompt=QUERY_PROMPT, include_original=True)
    r.top_k = settings.top_k
    return r
