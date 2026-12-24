from backend.integration.synthesis_adapter import SynthesisAgentAdapter


def make_state():
    return {
        "research_id": "research-001",
        "research_question": "Does feature engineering improve prediction accuracy?",
        "status": "completed",
        "current_step": "synthesis",
        "papers": [
            {
                "paper_id": "paper-001",
                "title": "Feature Engineering Study",
                "source": "arxiv",
                "url": "https://example.com/paper-001",
                "abstract": "Feature engineering improves prediction accuracy.",
            }
        ],
        "literature_notes": [
            {
                "paper_id": "paper-001",
                "research_question": "Does feature engineering improve prediction accuracy?",
                "methods": ["Comparative analysis"],
                "dataset": "Benchmark dataset",
                "findings": ["Feature engineering improved prediction accuracy."],
                "limitations": ["Limited dataset size."],
                "evidence": [
                    {
                        "paper_id": "paper-001",
                        "passage_id": "chunk-001",
                        "text": "Feature engineering improves prediction accuracy.",
                    }
                ],
            }
        ],
        "hypotheses": [
            {
                "hypothesis_id": "hypothesis-001",
                "research_question": "Does feature engineering improve prediction accuracy?",
                "statement": "Feature engineering improves accuracy.",
                "rationale": "Supported by literature.",
                "independent_variables": ["Feature engineering"],
                "dependent_variable": "Accuracy",
                "control_variables": [],
                "methodology": "Compare models with and without feature engineering.",
                "baseline": "Model without feature engineering",
                "evaluation_metrics": ["accuracy", "f1_score"],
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
        ],
        "experiment_results": [
            {
                "experiment_id": "experiment-001",
                "hypothesis_id": "hypothesis-001",
                "status": "completed",
                "metrics": {"accuracy": 0.94, "f1_score": 0.91},
                "confidence_intervals": {},
                "p_values": {},
                "effect_sizes": {},
                "leakage_flags": [],
                "summary": "Experiment completed successfully.",
            },
            {
                "experiment_id": "experiment-002",
                "hypothesis_id": "hypothesis-001",
                "status": "failed",
                "metrics": {},
                "confidence_intervals": {},
                "p_values": {},
                "effect_sizes": {},
                "leakage_flags": [],
                "summary": "Experiment failed.",
            },
        ],
        "critic_reports": [
            {
                "experiment_id": "experiment-001",
                "decision": "pass",
                "reasons": [],
                "metric_assessment": "Metrics valid.",
                "statistical_assessment": "Reviewed.",
                "leakage_assessment": "No leakage detected.",
                "unsupported_claims": [],
            },
            {
                "experiment_id": "experiment-002",
                "decision": "fail",
                "reasons": ["Experiment failed."],
                "metric_assessment": "No metrics.",
                "statistical_assessment": "Not available.",
                "leakage_assessment": "Not evaluated.",
                "unsupported_claims": [],
            },
        ],
        "errors": [],
    }


def test_synthesis_output():
    output = SynthesisAgentAdapter.synthesize(make_state())

    assert output.research_id == "research-001"
    assert output.title
    assert "Feature engineering" in output.methodology
    assert "experiment-001" in output.to_markdown()

    print("PASS: Synthesis output generated")


def test_shared_report_conversion():
    report = SynthesisAgentAdapter.to_shared_contract(make_state())

    assert report.report_id == "research-001"
    assert "abstract" in report.sections
    assert "full_markdown" in report.sections
    assert "paper-001" in report.citation_map
    assert report.experiment_ids == ["experiment-001"]

    print("PASS: Shared ResearchReport conversion")


def test_failed_experiment_excluded():
    report = SynthesisAgentAdapter.to_shared_contract(make_state())

    assert "experiment-002" not in report.experiment_ids
    assert "experiment-002" not in report.sections["results"]

    print("PASS: Failed experiment excluded from verified results")


def run_tests():
    test_synthesis_output()
    test_shared_report_conversion()
    test_failed_experiment_excluded()
    print("\nALL SYNTHESIS ADAPTER TESTS PASSED")


if __name__ == "__main__":
    run_tests()
