
"""
LangGraph orchestrator for the Autonomous Scientific Discovery Agent.

The workflow supports injectable functions for:
- Literature retrieval and review
- Hypothesis generation
- Experiment execution

Critic and synthesis steps have built-in defaults.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from backend.agents.critic_agent import run_critic_agent
from backend.agents.state import ResearchState
from backend.agents.synthesis_agent import run_synthesis_agent


AgentFunction = Callable[[ResearchState], dict[str, Any]]


def initialize_research(state: ResearchState) -> dict:
    """Start a research workflow."""
    return {
        "status": "running",
        "current_step": "literature_review",
    }


def make_retryable_node(
    node_function: AgentFunction,
    step_name: str,
    timeout_seconds: float | None = None,
) -> AgentFunction:
    """
    Wrap an agent with retries and optional execution timeout.

    max_retries=2 means one initial attempt plus two retries.

    Note: Python threads cannot be forcibly terminated. A timed-out
    function may continue running in its worker thread. Use process
    isolation for untrusted or potentially non-terminating workloads.
    """

    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")

    def retryable_node(state: ResearchState) -> dict:
        max_retries = state.get("max_retries", 2)
        previous_retries = state.get("retry_count", 0)

        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        collected_errors = []

        for attempt in range(max_retries + 1):
            executor = None

            try:
                if timeout_seconds is None:
                    result = node_function(state)
                else:
                    executor = ThreadPoolExecutor(max_workers=1)
                    future = executor.submit(node_function, state)

                    try:
                        result = future.result(timeout=timeout_seconds)
                    except FutureTimeout as error:
                        future.cancel()
                        raise TimeoutError(
                            f"{step_name} exceeded "
                            f"{timeout_seconds} seconds."
                        ) from error

                if not isinstance(result, dict):
                    raise TypeError(
                        f"{step_name} must return a dictionary."
                    )

                return {
                    **result,
                    "retry_count": previous_retries + attempt,
                    "errors": collected_errors,
                }

            except Exception as error:
                collected_errors.append(
                    f"{step_name}, attempt {attempt + 1}: "
                    f"{type(error).__name__}: {error}"
                )

            finally:
                if executor is not None:
                    executor.shutdown(
                        wait=False,
                        cancel_futures=True,
                    )

        return {
            "status": "failed",
            "current_step": f"{step_name}_failed",
            "retry_count": previous_retries + max_retries,
            "errors": collected_errors,
        }

    return retryable_node


def _run_optional_agent(
    state: ResearchState,
    agent_functions: dict[str, AgentFunction],
    agent_name: str,
    next_step: str,
) -> dict:
    """Run an injected agent, or safely skip it if not configured."""
    function = agent_functions.get(agent_name)

    if function is None:
        return {"current_step": next_step}

    result = function(state)

    if not isinstance(result, dict):
        raise TypeError(
            f"Agent '{agent_name}' must return a dictionary."
        )

    return {
        **result,
        "current_step": next_step,
    }


def _run_critic(state: ResearchState) -> dict:
    """Generate critic reports for available experiment results."""
    reports = []

    hypotheses = {
        hypothesis["hypothesis_id"]: hypothesis
        for hypothesis in state.get("hypotheses", [])
    }

    for experiment in state.get("experiment_results", []):
        hypothesis = hypotheses.get(experiment["hypothesis_id"])

        if hypothesis is None:
            raise ValueError(
                f"No hypothesis found for experiment "
                f"{experiment['experiment_id']}."
            )

        reports.append(
            run_critic_agent(
                experiment_result=experiment,
                hypothesis=hypothesis,
            )
        )

    return {
        "critic_reports": reports,
        "current_step": "synthesis",
    }


def _run_synthesis(state: ResearchState) -> dict:
    """Create the final Markdown report."""
    return {
        "final_report": run_synthesis_agent(state),
        "status": "completed",
        "current_step": "completed",
    }


def mark_workflow_failed(state: ResearchState) -> dict:
    """Mark the workflow as failed."""
    return {
        "status": "failed",
        "current_step": "failed",
    }


def route_after_step(
    state: ResearchState,
) -> Literal["continue", "failed"]:
    """Route failed workflows to the failure node."""
    if state.get("status") == "failed":
        return "failed"

    return "continue"


def build_research_graph(
    agent_functions: dict[str, AgentFunction] | None = None,
    timeout_seconds: float | None = None,
):
    """
    Build and compile the complete research workflow.

    Optional agent function keys:
        literature_review
        hypothesis_generation
        experiment_execution

    Each function receives ResearchState and returns a dictionary
    containing state updates.

    The experiment execution function should return actual
    ExperimentResult records. This orchestrator does not invent
    experimental results when no runner is configured.
    """
    agent_functions = agent_functions or {}

    safe_initialize = make_retryable_node(
        initialize_research,
        "initialize",
        timeout_seconds,
    )

    safe_literature = make_retryable_node(
        lambda state: _run_optional_agent(
            state,
            agent_functions,
            "literature_review",
            "hypothesis_generation",
        ),
        "literature_review",
        timeout_seconds,
    )

    safe_hypothesis = make_retryable_node(
        lambda state: _run_optional_agent(
            state,
            agent_functions,
            "hypothesis_generation",
            "experiment_execution",
        ),
        "hypothesis_generation",
        timeout_seconds,
    )

    safe_experiment = make_retryable_node(
        lambda state: _run_optional_agent(
            state,
            agent_functions,
            "experiment_execution",
            "critic_review",
        ),
        "experiment_execution",
        timeout_seconds,
    )

    safe_critic = make_retryable_node(
        _run_critic,
        "critic_review",
        timeout_seconds,
    )

    safe_synthesis = make_retryable_node(
        _run_synthesis,
        "synthesis",
        timeout_seconds,
    )

    workflow = StateGraph(ResearchState)

    workflow.add_node("initialize", safe_initialize)
    workflow.add_node("literature_review", safe_literature)
    workflow.add_node("hypothesis_generation", safe_hypothesis)
    workflow.add_node("experiment_execution", safe_experiment)
    workflow.add_node("critic_review", safe_critic)
    workflow.add_node("synthesis", safe_synthesis)
    workflow.add_node("mark_failed", mark_workflow_failed)

    workflow.add_edge(START, "initialize")

    workflow.add_conditional_edges(
        "initialize",
        route_after_step,
        {
            "continue": "literature_review",
            "failed": "mark_failed",
        },
    )

    workflow.add_conditional_edges(
        "literature_review",
        route_after_step,
        {
            "continue": "hypothesis_generation",
            "failed": "mark_failed",
        },
    )

    workflow.add_conditional_edges(
        "hypothesis_generation",
        route_after_step,
        {
            "continue": "experiment_execution",
            "failed": "mark_failed",
        },
    )

    workflow.add_conditional_edges(
        "experiment_execution",
        route_after_step,
        {
            "continue": "critic_review",
            "failed": "mark_failed",
        },
    )

    workflow.add_conditional_edges(
        "critic_review",
        route_after_step,
        {
            "continue": "synthesis",
            "failed": "mark_failed",
        },
    )

    workflow.add_conditional_edges(
        "synthesis",
        route_after_step,
        {
            "continue": END,
            "failed": "mark_failed",
        },
    )

    workflow.add_edge("mark_failed", END)

    checkpointer = MemorySaver()

    return workflow.compile(checkpointer=checkpointer)
