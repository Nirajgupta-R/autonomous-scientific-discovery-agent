from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.agents.literature_reviewer import review_paper
from backend.integration.vector_store_adapter import paper_to_record


class LiteratureReviewerAdapter:
    """Connect Person 2 papers to Person 1 Literature Reviewer."""

    def review(
        self,
        paper: Any,
        research_question: str,
        extract_review: Callable[
            [dict[str, Any], str], dict[str, Any]
        ],
    ) -> dict[str, Any]:
        if not research_question.strip():
            raise ValueError("Research question cannot be empty.")

        paper_record = paper_to_record(paper)

        def extraction_callback(
            record: dict[str, Any],
        ) -> dict[str, Any]:
            return extract_review(record, research_question)

        return review_paper(
            paper=paper_record,
            extract_review=extraction_callback,
        )
