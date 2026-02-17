# `rag_v0` — Minimal RAG (PDF → Chroma → Q&A)

This is a small “RAG v0” pipeline:

1) Load PDFs into LangChain `Document` pages  
2) Split into chunk `Document`s  
3) Embed + store in a persisted Chroma collection  
4) Retrieve top‑`k` chunks and ask an LLM using a citation-style prompt

## Requirements

- Python version: `3.11.9` (see `rag_v0/.python-version`)
- An OpenAI API key

## Quickstart

### 1) Create a virtual environment

From the repo root:

```bash
python3 -m venv rag_v0/.venv
source rag_v0/.venv/bin/activate
```

Windows (PowerShell):

```powershell
py -m venv rag_v0\.venv
rag_v0\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```bash
pip install -r rag_v0/requirements.txt
```

### 3) Configure environment variables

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

## Project layout

- `rag_v0/src/ingest.py`: PDF → pages → chunks → Chroma
- `rag_v0/src/app.py`: interactive Q&A loop (retrieve → prompt → LLM → citation check)
- `rag_v0/src/rag_prompt.py`: prompt template (system rules + question + context)
- `rag_v0/src/utils.py`: context formatting + citation parsing helpers

## Notes

- The vector DB lives in your `--persist_dir`. Delete it or pass `--rebuild` to re-index.
- Don’t commit secrets: keep keys in `rag_v0/.env` (it’s gitignored).
