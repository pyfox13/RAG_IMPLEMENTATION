# `rag_v0` (minimal RAG)

This folder contains a small PDF → embeddings → Chroma (persisted) → retrieval → LLM Q&A pipeline.

## Setup

1) Install deps:

```bash
pip install -r rag_v0/requirements.txt
```

2) Create env file:

```bash
cp rag_v0/.env.example rag_v0/.env
```

Set at least:
- `OPENAI_API_KEY`
- `OPENAI_MODEL` (chat model)
- `OPENAI_EMBEDDING_MODEL`

## Ingest PDFs (build the vector DB)

Put PDFs in `rag_v0/data/pdfs/`, then run:

```bash
python rag_v0/src/ingest.py \
  --pdf_dir rag_v0/data/pdfs \
  --persist_dir rag_v0/index/chroma_db \
  --collection rag_v0 \
  --rebuild
```

What ingestion does:
- Loads each PDF into page `Document`s (via `PyPDFLoader`)
- Adds metadata (`doc_id`, `source`)
- Splits pages into chunk `Document`s (`RecursiveCharacterTextSplitter`)
- Adds chunk metadata (`chunk_id`, `ingested_at`)
- Stores chunks in Chroma under `--persist_dir` + `--collection`

## Ask questions (interactive)

```bash
python rag_v0/src/app.py --persist_dir rag_v0/index/chroma_db --collection rag_v0 -k 4
```

What the app does:
- Retrieves the top `k` most relevant chunks for your question
- Formats them into a `CONTEXT` block with citation keys like `[doc_id#p3]`
- Sends `QUESTION + CONTEXT` into the prompt (`rag_prompt.py`)
- Extracts citations from the model answer and logs unsupported citations

