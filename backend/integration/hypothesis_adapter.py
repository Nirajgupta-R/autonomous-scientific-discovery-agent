from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.agents.hypothesis_generator import generate_hypothesis
from backend.integration.vector_store_adapter import _read_field
from backend.schemas import Hypothesis as SharedHypothesis


class HypothesisGeneratorAdapter:
    """Connect Person 1 Hypothesis Generator to shared contracts."""

    def generate(
        self,
        literature_notes: list[dict[str, Any]],
        extract_hypothesis: Callable[
            [list[dict[str, Any]]], dict[str, Any]
        ],
    ) -> dict[str, Any]:
        """Generate a fully validated Person 1 hypothesis."""

        return generate_hypothesis(
            literature_notes=literature_notes,
            extract_hypothesis=extract_hypothesis,
        )

    @staticmethod
    def to_shared_contract(
        hypothesis: dict[str, Any],
    ) -> SharedHypothesis:
        """Convert to Person 2 schema without changing the original."""

        return SharedHypothesis(
            hypothesis_id=hypothesis["hypothesis_id"],
            research_question=hypothesis["research_question"],
            statement=hypothesis["statement"],
            rationale=hypothesis["rationale"],
            supporting_paper_ids=hypothesis["supporting_paper_ids"],
            baseline=hypothesis["baseline"],
            metrics=hypothesis["evaluation_metrics"],
            methodology=hypothesis["methodology"],
        )
