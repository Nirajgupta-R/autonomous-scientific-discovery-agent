from backend.integration.experiment_adapter import ExperimentRunnerAdapter
from backend.schemas import (
    ExperimentRequest,
    ExperimentResult,
)


def create_hypothesis():
    return {
        "hypothesis_id": "hypothesis-001",
        "research_question": "Does feature engineering improve accuracy?",
    }


def test_create_experiment_request():
    request = ExperimentRunnerAdapter.create_request(
        experiment_id="experiment-001",
        hypothesis=create_hypothesis(),
        dataset_ref="dataset-v1",
        code_or_template_ref="experiment.py",
        parameters={"test_size": 0.2},
    )

    assert isinstance(request, ExperimentRequest)
    assert request.experiment_id == "experiment-001"
    assert request.hypothesis_id == "hypothesis-001"
    assert request.dataset_ref == "dataset-v1"
    assert request.parameters["test_size"] == 0.2


def test_successful_result_conversion():
    result = ExperimentResult(
        experiment_id="experiment-001",
        status="succeeded",
        metrics={"accuracy": 0.94},
        stdout="Experiment completed successfully.",
    )

    converted = ExperimentRunnerAdapter.to_agent_result(result)

    assert converted["experiment_id"] == "experiment-001"
    assert converted["status"] == "completed"
    assert converted["metrics"]["accuracy"] == 0.94
    assert "completed successfully" in converted["summary"]


def test_timeout_result_conversion():
    result = ExperimentResult(
        experiment_id="experiment-002",
        status="timeout",
        error_message="Execution timed out.",
    )

    converted = ExperimentRunnerAdapter.to_agent_result(result)

    assert converted["status"] == "failed"
    assert "Execution timed out." in converted["summary"]


def test_rejected_result_conversion():
    result = ExperimentResult(
        experiment_id="experiment-003",
        status="rejected",
        error_message="Code validation failed.",
    )

    converted = ExperimentRunnerAdapter.to_agent_result(result)

    assert converted["status"] == "failed"
    assert "Code validation failed." in converted["summary"]
