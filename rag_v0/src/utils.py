from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Iterable, Set, Tuple

CITATION_RE = re.compile(r"\[(?P<doc_id>[^#\]]+)#p(?P<page>\d+)\]")


def doc_id_from_metadata(md: Dict[str, Any]) -> str:
    return str(md.get("doc_id") or md.get("id") or "unknown-doc")

def stable_doc_id(pdf_path: Any) -> str:
    """
    Deterministic doc identifier so you can rebuild the index and keep stable
    citations.
    """
    h = hashlib.sha1(str(pdf_path.resolve()).encode("utf-8")).hexdigest()[:10]
    return f"{pdf_path.stem}-{h}"

def page_label_from_metadata(md: Dict[str, Any]) -> int:
    """
    Prefer `page_label` if present; otherwise convert zero-based `page` -> one-based display.
    """
    if md.get("page_label") is not None:
        try:
            return int(str(md["page_label"]))
        except Exception:
            pass

    page0 = md.get("page", 0)
    try:
        return int(page0) + 1
    except Exception:
        return 1


def format_context(docs: Iterable[Any]) -> str:
    """
    Convert retrieved Documents into a prompt-friendly string.
    Each block starts with a citation key the model can reuse: `[doc_id#p<page>] ...`.
    """
    chunks: list[str] = []
    for doc in docs:
        md = getattr(doc, "metadata", {}) or {}
        doc_id = doc_id_from_metadata(md)
        page_label = page_label_from_metadata(md)
        content = getattr(doc, "page_content", "")
        chunks.append(f"SOURCE: {doc_id}#p{page_label}\nTEXT: {content}".strip())
    return "\n\n".join(chunks).strip()


def extract_citations(text: str) -> Set[Tuple[str, int]]:
    """Extract citation keys like `[doc_id#p3]` from the model's answer."""
    return {(m.group("doc_id"), int(m.group("page"))) for m in CITATION_RE.finditer(text)}


def supported_citations(docs: Iterable[Any]) -> Set[Tuple[str, int]]:
    """Return the set of citation keys supported by the retrieved documents."""
    out: Set[Tuple[str, int]] = set()
    for doc in docs:
        md = getattr(doc, "metadata", {}) or {}
        out.add((doc_id_from_metadata(md), page_label_from_metadata(md)))
    return out
