import argparse
import logging
import os
import time

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag_prompt import RAG_PROMPT
from utils import extract_citations, format_context, supported_citations

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger("rag_v0")


def main() -> None:
    load_dotenv()

    ap = argparse.ArgumentParser()
    ap.add_argument("--persist_dir", required=True)
    ap.add_argument("--collection", default="rag_v0")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    vs = Chroma(
        collection_name=args.collection,
        embedding_function=embeddings,
        persist_directory=args.persist_dir,
    )

    retriever = vs.as_retriever(search_kwargs={"k": args.k})
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))

    print("RAG v0 interactive mode. Type a question, or Ctrl-C to exit.\n")

    try:
        while True:
            q = input("Question: ").strip()
            if not q:
                continue

            t0 = time.perf_counter()
            docs = retriever.invoke(q)
            t_retr = (time.perf_counter() - t0) * 1000

            context = format_context(docs)
            messages = RAG_PROMPT.format_messages(question=q, context=context)

            t1 = time.perf_counter()
            resp = llm.invoke(messages)
            t_llm = (time.perf_counter() - t1) * 1000

            answer = resp.content if hasattr(resp, "content") else str(resp)

            cited = extract_citations(answer)
            supported = supported_citations(docs)
            unsupported = cited - supported

            meta = getattr(resp, "usage_metadata", None) or {}
            retrieved_docs = []
            for doc in docs:
                md = getattr(doc, "metadata", {}) or {}
                retrieved_docs.append(
                    {
                        "doc_id": md.get("doc_id") or md.get("id"),
                        "page": md.get("page"),
                        "page_label": md.get("page_label"),
                        "chunk_id": md.get("chunk_id"),
                    }
                )

            log.info(
                {
                    "event": "rag_v0_query",
                    "question": q,
                    "k": args.k,
                    "retrieval_ms": round(t_retr, 2),
                    "llm_ms": round(t_llm, 2),
                    "input_tokens": meta.get("input_tokens"),
                    "output_tokens": meta.get("output_tokens"),
                    "total_tokens": meta.get("total_tokens"),
                    "retrieved_docs": retrieved_docs,
                    "unsupported_citations": sorted(unsupported),
                }
            )

            if unsupported:
                log.warning(
                    "Model cited sources not in retrieved docs: %s", sorted(unsupported)
                )

            print(f"\nA> {answer}\n")
    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()
