
import pytest

from backend.agents.state import create_initial_state
from backend.agents.orchestrator import (
    build_research_graph,
    make_retryable_node,
)


def test_research_state_initialization():
    state = create_initial_state(
        "test-001",
        "Does feature selection improve model performance?",
    )

    assert state["research_id"] == "test-001"
    assert state["status"] == "queued"
    assert state["retry_count"] == 0
    assert state["max_retries"] == 2
    assert state["papers"] == []
    assert state["hypotheses"] == []


def test_orchestrator_completes_full_workflow():
    graph = build_research_graph()

    state = create_initial_state(
        "test-002",
        "Does feature selection improve model performance?",
    )

    result = graph.invoke(
        state,
        config={"configurable": {"thread_id": "test-002"}},
    )

    assert result["status"] == "running" or result["status"] == "completed"
    assert result["current_step"] == "completed"
    assert "Scientific Research Report" in result["final_report"]


def test_retry_mechanism():
    calls = {"count": 0}

    def failing_agent(state):
        calls["count"] += 1
        raise ValueError("Temporary failure")

    safe_agent = make_retryable_node(
        failing_agent,
        "test_agent",
    )

    result = safe_agent({
        "max_retries": 2,
        "retry_count": 0,
    })

    assert calls["count"] == 3
    assert result["status"] == "failed"
    assert len(result["errors"]) == 3


def test_successful_agent_execution():
    calls = {"count": 0}

    def successful_agent(state):
        calls["count"] += 1
        return {
            "status": "running",
            "current_step": "completed_test",
        }

    safe_agent = make_retryable_node(
        successful_agent,
        "test_agent",
    )

    result = safe_agent({
        "max_retries": 2,
        "retry_count": 0,
    })

    assert calls["count"] == 1
    assert result["current_step"] == "completed_test"
    assert result["errors"] == []


def test_checkpoint_retrieval():
    graph = build_research_graph()

    config = {
        "configurable": {
            "thread_id": "checkpoint-test-001",
        }
    }

    state = create_initial_state(
        "checkpoint-test-001",
        "Test checkpoint functionality",
    )

    graph.invoke(state, config=config)

    saved = graph.get_state(config)

    assert saved.values["research_id"] == "checkpoint-test-001"
    assert saved.values["status"] == "completed"
    assert saved.values["current_step"] == "completed"
    assert "final_report" in saved.values


def test_orchestrator_uses_injected_agent_functions():
    calls = []

    def literature_agent(state):
        calls.append("literature")
        return {"literature_notes": []}

    def hypothesis_agent(state):
        calls.append("hypothesis")
        return {"hypotheses": []}

    def experiment_agent(state):
        calls.append("experiment")
        return {"experiment_results": []}

    graph = build_research_graph(
        agent_functions={
            "literature_review": literature_agent,
            "hypothesis_generation": hypothesis_agent,
            "experiment_execution": experiment_agent,
        }
    )

    state = create_initial_state(
        "test-injected",
        "Test injected agents",
    )

    result = graph.invoke(
        state,
        config={"configurable": {"thread_id": "test-injected"}},
    )

    assert calls == ["literature", "hypothesis", "experiment"]
    assert result["status"] == "completed"
    assert "final_report" in result


def test_orchestrator_marks_workflow_failed_after_retries():
    calls = {"count": 0}

    def failing_literature_agent(state):
        calls["count"] += 1
        raise RuntimeError("Literature service unavailable")

    graph = build_research_graph(
        agent_functions={
            "literature_review": failing_literature_agent,
        }
    )

    state = create_initial_state(
        "test-failure",
        "Test failure handling",
        max_retries=1,
    )

    result = graph.invoke(
        state,
        config={"configurable": {"thread_id": "test-failure"}},
    )

    assert calls["count"] == 2
    assert result["status"] == "failed"
    assert result["current_step"] == "failed"
    assert any(
        "Literature service unavailable" in error
        for error in result["errors"]
    )


def test_retryable_node_rejects_invalid_timeout():
    with pytest.raises(ValueError, match="positive"):
        make_retryable_node(
            lambda state: {},
            "test_agent",
            timeout_seconds=0,
        )
