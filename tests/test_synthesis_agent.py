
import pytest

from backend.agents.state import create_initial_state
from backend.agents.synthesis_agent import (
    SynthesisOutput,
    run_synthesis_agent,
    synthesize_research,
)


@pytest.fixture
def research_state():
    state = create_initial_state(
        "research-001",
        "Does feature selection improve model performance?",
    )

    state["papers"] = [
        {
            "paper_id": "paper-001",
            "title": "Feature Selection Study",
            "source": "arXiv",
            "url": "https://example.org/paper-001",
            "abstract": "A study of feature selection.",
        }
    ]

    state["literature_notes"] = [
        {
            "paper_id": "paper-001",
            "research_question": "Does feature selection help?",
            "methods": "Comparative model evaluation",
            "dataset": "Benchmark dataset",
            "findings": ["Feature selection improved F1-score."],
            "limitations": ["Small dataset."],
            "evidence": [
                {
                    "paper_id": "paper-001",
                    "passage_id": "passage-001",
                    "text": "Feature selection improved F1-score.",
                }
            ],
        }
    ]

    state["hypotheses"] = [
        {
            "hypothesis_id": "hyp-001",
            "research_question": "Does feature selection help?",
            "statement": "Feature selection improves F1-score.",
            "rationale": "Relevant features may improve generalization.",
            "independent_variables": ["Feature selection"],
            "dependent_variable": "F1-score",
            "control_variables": ["Dataset", "Model"],
            "methodology": "Compare two model configurations.",
            "baseline": "Model without feature selection.",
            "evaluation_metrics": ["f1_score"],
            "supporting_paper_ids": ["paper-001"],
            "evidence": [
                {
                    "paper_id": "paper-001",
                    "passage_id": "passage-001",
                    "text": "Feature selection improved F1-score.",
                }
            ],
            "status": "validated",
        }
    ]

    return state


def test_synthesis_returns_structured_output(research_state):
    result = synthesize_research(research_state)

    assert isinstance(result, SynthesisOutput)
    assert result.research_id == "research-001"
    assert result.research_question


def test_synthesis_includes_required_sections(research_state):
    report = run_synthesis_agent(research_state)

    required_sections = [
        "Abstract",
        "Introduction",
        "Methodology",
        "Results",
        "Discussion",
        "Limitations",
        "References",
        "Evidence Gaps",
    ]

    for section in required_sections:
        assert f"## {section}" in report


def test_synthesis_preserves_evidence_citation(research_state):
    result = synthesize_research(research_state)

    assert any(
        "paper-001" in reference
        for reference in result.references
    )

    assert "[paper-001:passage-001]" in result.abstract


def test_synthesis_marks_missing_experiments(research_state):
    result = synthesize_research(research_state)

    assert "No experiments have been reported" in result.results
    assert any(
        "No experiment results" in gap
        for gap in result.evidence_gaps
    )


def test_synthesis_does_not_claim_unrun_experiment(research_state):
    research_state["experiment_results"] = [
        {
            "experiment_id": "exp-001",
            "hypothesis_id": "hyp-001",
            "status": "not_run",
            "metrics": {},
            "confidence_intervals": {},
            "p_values": {},
            "effect_sizes": {},
            "leakage_flags": [],
            "summary": "Experiment was not executed.",
        }
    ]

    result = synthesize_research(research_state)

    assert "not_run" in result.results
    assert "No completed experimental result is claimed" in result.results


def test_synthesis_reports_completed_experiment(research_state):
    research_state["experiment_results"] = [
        {
            "experiment_id": "exp-001",
            "hypothesis_id": "hyp-001",
            "status": "completed",
            "metrics": {"f1_score": 0.86},
            "confidence_intervals": {
                "f1_score": (0.82, 0.89)
            },
            "p_values": {"f1_score": 0.02},
            "effect_sizes": {"f1_score": 0.45},
            "leakage_flags": [],
            "summary": "The model achieved an F1-score of 0.86.",
        }
    ]

    result = synthesize_research(research_state)

    assert "exp-001" in result.results
    assert "0.86" in result.results
    assert "No experiment results were provided." not in result.evidence_gaps


def test_synthesis_handles_empty_research_state():
    state = create_initial_state(
        "empty-001",
        "A research question without collected evidence",
    )

    result = synthesize_research(state)

    assert result.references == []
    assert result.evidence_gaps
    assert "No experiments have been reported" in result.results
