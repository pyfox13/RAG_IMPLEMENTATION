from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils import stable_doc_id



def load_pdf_pages(pdf_path: Path) -> list[Document]:
    """
    Load a PDF into a list of LangChain `Document` objects (typically one per page).

    - `page_content` contains extracted text for the page.
    - `metadata` contains loader metadata (we add `doc_id` and normalize `source`).
    """
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    doc_id = stable_doc_id(pdf_path)
    for doc in pages:
        doc.metadata = doc.metadata or {}
        doc.metadata["doc_id"] = doc_id
        doc.metadata["source"] = str(pdf_path)
    return pages

def chunk_pages(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """
    Split page `Document`s into smaller chunk `Document`s for embedding/RAG.

    - Returns NEW `Document` objects (chunks) with smaller `page_content`.
    - Copies page metadata (`doc_id` / `source` / `page`) onto each chunk.
    - Adds `chunk_id` and `ingested_at` to each chunk's metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(pages)

    now = datetime.now(timezone.utc).isoformat()
    for i, chunk in enumerate(chunks):
        md = chunk.metadata or {}
        # `page` is usually a zero-based index from the PDF loader; default -1 means missing.
        md["chunk_id"] = f"{md.get('doc_id', 'unknown')}:{md.get('page', -1)}:{i}"
        md["ingested_at"] = now
        chunk.metadata = md
    return chunks

def main() -> None:
    """CLI entrypoint: load PDFs, chunk them, and store in a persisted Chroma collection."""
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf_dir", required=True)
    ap.add_argument("--persist_dir", required=True)
    ap.add_argument("--collection", default="rag_v0")
    ap.add_argument("--chunk_size", type=int, default=1200)
    ap.add_argument("--chunk_overlap", type=int, default=200)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    pdf_dir = Path(args.pdf_dir)
    persist_dir = Path(args.persist_dir)

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemError(f"No PDFs found in: {pdf_dir}")
    
    if args.rebuild and persist_dir.exists():
        shutil.rmtree(persist_dir)

    pages: list[Document] = []
    for pdf_path in pdfs:
        pages.extend(load_pdf_pages(pdf_path))

    chunks = chunk_pages(pages, args.chunk_size, args.chunk_overlap)
    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    vs = Chroma(
        collection_name=args.collection,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    vs.add_documents(chunks)

    manifest = {
        "collection": args.collection,
        "persist_dir": str(persist_dir),
        "pdfs": [str(p) for p in pdfs],
        "num_pages": len(pages),
        "num_chunks": len(chunks),
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    persist_dir.mkdir(parents=True, exist_ok=True)
    (persist_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()

    
