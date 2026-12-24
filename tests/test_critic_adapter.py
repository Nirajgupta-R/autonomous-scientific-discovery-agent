from backend.integration.critic_adapter import CriticAgentAdapter


def make_hypothesis():
    return {
        "hypothesis_id": "hypothesis-001",
        "research_question": "Does feature engineering improve accuracy?",
        "statement": "Feature engineering improves model accuracy.",
        "rationale": "Literature evidence supports feature engineering.",
        "independent_variables": ["feature engineering"],
        "dependent_variable": "accuracy",
        "control_variables": [],
        "methodology": "Compare models with and without feature engineering.",
        "baseline": "Model without feature engineering",
        "evaluation_metrics": ["accuracy", "f1_score"],
        "supporting_paper_ids": ["paper-001"],
        "evidence": [
            {
                "paper_id": "paper-001",
                "passage_id": "chunk-001",
                "text": "Feature engineering improves accuracy.",
            }
        ],
        "status": "validated",
    }


def make_experiment():
    return {
        "experiment_id": "experiment-001",
        "hypothesis_id": "hypothesis-001",
        "status": "completed",
        "metrics": {"accuracy": 0.94, "f1_score": 0.91},
        "confidence_intervals": {
            "accuracy": [0.92, 0.96],
            "f1_score": [0.88, 0.94],
        },
        "p_values": {},
        "effect_sizes": {"accuracy": 0.3, "f1_score": 0.25},
        "leakage_flags": [],
        "summary": "Completed successfully.",
    }


def test_successful_evaluation():
    report = CriticAgentAdapter.evaluate(
        make_experiment(), make_hypothesis()
    )
    assert report["decision"] == "pass"
    print("PASS: Successful experiment evaluation")


def test_warning_evaluation():
    experiment = make_experiment()
    experiment["confidence_intervals"] = {}
    experiment["effect_sizes"] = {}

    report = CriticAgentAdapter.evaluate(
        experiment, make_hypothesis()
    )
    assert report["decision"] == "warning"
    print("PASS: Missing statistical evidence produces warning")


def test_leakage_evaluation():
    experiment = make_experiment()
    experiment["leakage_flags"] = ["Possible data leakage detected"]

    report = CriticAgentAdapter.evaluate(
        experiment, make_hypothesis()
    )
    assert report["decision"] == "fail"
    print("PASS: Data leakage produces failure")


def test_shared_contract_conversion():
    report = CriticAgentAdapter.evaluate(
        make_experiment(), make_hypothesis()
    )
    shared_report = CriticAgentAdapter.to_shared_contract(report)

    assert shared_report.experiment_id == "experiment-001"
    assert shared_report.verdict == report["decision"]
    assert len(shared_report.checks) == 4
    assert "assessment" in shared_report.statistical_summary

    print("PASS: Person 1 report converted to Person 2 schema")


def run_tests():
    test_successful_evaluation()
    test_warning_evaluation()
    test_leakage_evaluation()
    test_shared_contract_conversion()
    print("\nALL CRITIC ADAPTER TESTS PASSED")


if __name__ == "__main__":
    run_tests()
