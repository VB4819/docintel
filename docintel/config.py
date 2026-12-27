import os
from dataclasses import dataclass

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")  # never ship traces out


@dataclass(frozen=True)
class Settings:
    mode: str = os.getenv("DOCINTEL_MODE", "offline")  # offline | online
    index_root: str = os.getenv("DOCINTEL_INDEX", "indexes")
    openai_llm: str = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    ollama_llm: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    top_k: int = 5
    fetch_k: int = 20

    @property
    def index_dir(self) -> str:
        # one index per encoder: 384-dim and 1536-dim vectors cannot be mixed
        return os.path.join(self.index_root, self.mode)


def get_embeddings(s: Settings):
    if s.mode == "online":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model="text-embedding-3-small")  # 1536-dim
    os.environ["HF_HUB_OFFLINE"] = os.getenv("HF_HUB_OFFLINE", "1")
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")  # 384-dim


def get_llm(s: Settings, model: str | None = None):
    if s.mode == "online":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model or s.openai_llm)
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model or s.ollama_llm, temperature=0)
