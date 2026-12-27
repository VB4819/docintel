# DocIntel
Multi-query hybrid RAG: MultiQueryRetriever + BM25 + FAISS IndexFlatL2, fused with RRF.

## Setup (Python 3.11 or 3.12)
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Offline (air-gapped, 384-dim)
While still connected, install Ollama, run `ollama pull llama3.1:8b`, then cache the encoder:

    python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
    python -m docintel.cli ingest data/corpus
    python -m docintel.cli ask "How many leave days?"

## Online (1536-dim, not air-gapped)
    export DOCINTEL_MODE=online OPENAI_API_KEY=...
Then ingest again. The default model is gpt-6-luna.

## Evaluate
    python -m docintel.evaluate data/questions.jsonl --models MODEL_A MODEL_B --prices MODEL_A=IN,OUT MODEL_B=IN,OUT
The two sample questions only check that it runs. For real numbers use 10K+ chunks and
100+ questions whose `evidence` is copied from your corpus.
Cost covers answer generation only, not query expansion.
Accuracy is substring match, so read the misses by hand.

## Web interface
Build the offline index, then start the local web server:

    python -m docintel.cli ingest data/corpus
    python app.py

Open `http://localhost:8000`. The search API is available at `POST /api/search`.
