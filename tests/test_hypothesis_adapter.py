import pytest

from backend.integration.hypothesis_adapter import HypothesisGeneratorAdapter


def create_literature_notes():
    return [
        {
            "paper_id": "paper-001",
            "research_question": "How does feature engineering affect accuracy?",
            "methods": "Experimental comparison",
            "dataset": "Benchmark dataset",
            "findings": ["Feature engineering improves prediction accuracy"],
            "limitations": ["Limited dataset size"],
            "evidence": [
                {
                    "paper_id": "paper-001",
                    "passage_id": "chunk-001",
                    "text": "Feature engineering improves prediction accuracy.",
                }
            ],
        }
    ]


def create_extractor(notes):
    return {
        "hypothesis_id": "hypothesis-001",
        "research_question": "How does feature engineering affect accuracy?",
        "statement": "Feature engineering will improve model accuracy.",
        "rationale": "Relevant literature reports improved prediction accuracy.",
        "independent_variables": ["Feature engineering technique"],
        "dependent_variable": "Prediction accuracy",
        "control_variables": ["Training dataset", "Model type"],
        "methodology": "Compare models with and without feature engineering.",
        "baseline": "Model without feature engineering",
        "evaluation_metrics": ["Accuracy", "F1 score"],
        "supporting_paper_ids": ["paper-001"],
        "evidence": [
            {
                "paper_id": "paper-001",
                "passage_id": "chunk-001",
                "text": "Feature engineering improves prediction accuracy.",
            }
        ],
        "status": "validated",
    }


def test_hypothesis_generation_and_shared_conversion():
    adapter = HypothesisGeneratorAdapter()
    notes = create_literature_notes()

    hypothesis = adapter.generate(
        notes,
        lambda literature: create_extractor(literature),
    )

    shared = adapter.to_shared_contract(hypothesis)

    assert hypothesis["hypothesis_id"] == "hypothesis-001"
    assert hypothesis["independent_variables"] == [
        "Feature engineering technique"
    ]
    assert hypothesis["dependent_variable"] == "Prediction accuracy"

    assert shared.hypothesis_id == "hypothesis-001"
    assert shared.metrics == ["Accuracy", "F1 score"]
    assert shared.supporting_paper_ids == ["paper-001"]

    # Conversion must not remove Person 1's richer fields.
    assert hypothesis["evidence"][0]["passage_id"] == "chunk-001"
    assert hypothesis["control_variables"] == ["Training dataset", "Model type"]


def test_hypothesis_adapter_rejects_invalid_evidence():
    adapter = HypothesisGeneratorAdapter()
    notes = create_literature_notes()

    def invalid_extractor(literature):
        result = create_extractor(literature)
        result["evidence"][0]["text"] = "Unsupported evidence."
        return result

    with pytest.raises(ValueError):
        adapter.generate(notes, invalid_extractor)


def test_hypothesis_adapter_rejects_empty_literature():
    adapter = HypothesisGeneratorAdapter()

    with pytest.raises(ValueError):
        adapter.generate([], lambda notes: {})
