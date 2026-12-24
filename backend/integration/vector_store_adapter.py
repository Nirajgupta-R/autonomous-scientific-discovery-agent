from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.database.vector_store import BaseVectorStore


def _read_field(obj: Any, field: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(field, default)
    return getattr(obj, field, default)


def paper_to_record(paper: Any) -> dict[str, Any]:
    if paper is None:
        raise ValueError("Cannot convert an empty paper.")

    paper_id = _read_field(paper, "paper_id")
    if not paper_id:
        raise ValueError("Paper is missing paper_id.")

    return {
        "paper_id": str(paper_id),
        "title": str(_read_field(paper, "title", "") or ""),
        "source": str(_read_field(paper, "source", "") or ""),
        "url": str(_read_field(paper, "url", "") or ""),
        "abstract": str(_read_field(paper, "abstract", "") or ""),
        "publication_status": str(
            _read_field(paper, "publication_status", "unknown") or "unknown"
        ),
    }


class VectorStoreSearchAdapter:
    def __init__(self, vector_store: BaseVectorStore) -> None:
        self.vector_store = vector_store

    def search(
        self,
        query: str,
        top_k: int = 5,
        paper_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        results = self.vector_store.search_chunks(
            query=query,
            top_k=top_k,
            paper_ids=paper_ids,
        )

        passages = []
        for result in results:
            paper_id = _read_field(result, "paper_id")
            chunk_id = _read_field(result, "chunk_id")
            content = _read_field(result, "content")

            if not paper_id or not chunk_id or not content:
                continue

            passage = {
                "paper_id": str(paper_id),
                "passage_id": str(chunk_id),
                "text": str(content),
                "score": _read_field(result, "score"),
            }

            page_number = _read_field(result, "page_number")
            section = _read_field(result, "section")

            if page_number is not None:
                passage["page_number"] = page_number
            if section:
                passage["section"] = str(section)

            passages.append(passage)

        return passages
