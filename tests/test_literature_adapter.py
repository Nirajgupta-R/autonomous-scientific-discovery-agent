import pytest

from backend.integration.literature_adapter import LiteratureReviewerAdapter
from backend.schemas import Paper


def create_paper():
    return Paper(
        paper_id="paper-001",
        source="arxiv",
        title="Machine Learning Research",
        abstract=(
            "Machine learning improves prediction accuracy "
            "using feature engineering."
        ),
    )


def create_extractor():
    def extractor(paper, question):
        return {
            "paper_id": paper["paper_id"],
            "research_question": question,
            "methods": "Experimental comparison",
            "dataset": "Benchmark dataset",
            "findings": ["Feature engineering improved prediction accuracy"],
            "limitations": ["Limited dataset size"],
            "evidence": [
                {
                    "paper_id": paper["paper_id"],
                    "passage_id": "chunk-001",
                    "text": (
                        "Machine learning improves prediction accuracy "
                        "using feature engineering."
                    ),
                }
            ],
        }

    return extractor


def test_literature_adapter_returns_validated_review():
    adapter = LiteratureReviewerAdapter()
    question = "How does feature engineering affect prediction accuracy?"

    result = adapter.review(
        create_paper(),
        question,
        create_extractor(),
    )

    assert result["paper_id"] == "paper-001"
    assert result["research_question"] == question
    assert result["findings"]
    assert result["evidence"][0]["passage_id"] == "chunk-001"


def test_literature_adapter_rejects_invalid_evidence():
    adapter = LiteratureReviewerAdapter()

    def invalid_extractor(paper, question):
        result = create_extractor()(paper, question)
        result["evidence"][0]["text"] = "This text is not in the abstract."
        return result

    with pytest.raises(ValueError):
        adapter.review(
            create_paper(),
            "How does feature engineering affect prediction accuracy?",
            invalid_extractor,
        )


def test_literature_adapter_rejects_empty_question():
    adapter = LiteratureReviewerAdapter()

    with pytest.raises(ValueError):
        adapter.review(
            create_paper(),
            "   ",
            create_extractor(),
        )
