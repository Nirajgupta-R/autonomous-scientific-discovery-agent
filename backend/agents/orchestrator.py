"""
LangGraph orchestrator for the Autonomous Scientific Discovery Agent.

Responsibilities:
- Managing the research workflow
- Routing between research agents
- Tracking execution status
- Handling retries and failures
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Literal

from langgraph.graph import StateGraph, START, END

from backend.agents.state import ResearchState

from langgraph.checkpoint.memory import MemorySaver
from dataclasses import dataclass
from typing import Any

from backend.database.vector_store import BaseVectorStore
from backend.execution.experiment_runner import ExperimentRunner
from backend.integration.vector_store_adapter import (
    VectorStoreSearchAdapter,
    paper_to_record,
)
from backend.integration.literature_adapter import LiteratureReviewerAdapter
from backend.integration.hypothesis_adapter import HypothesisGeneratorAdapter
from backend.integration.experiment_adapter import ExperimentRunnerAdapter
from backend.integration.critic_adapter import CriticAgentAdapter
from backend.integration.synthesis_adapter import SynthesisAgentAdapter
from backend.rag.retriever import retrieve_for_research


def initialize_research(state: ResearchState) -> dict:
    """Initialize a new research workflow."""

    return {
        "status": "running",
        "current_step": "literature_review",
    }


def make_retryable_node(
    node_function: Callable[[ResearchState], dict],
    step_name: str,
    timeout_seconds: float | None = None,
) -> Callable[[ResearchState], dict]:
    """Wrap an agent with retries, optional timeout, and failure handling."""

    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    def retryable_node(state: ResearchState) -> dict:
        max_retries = state.get("max_retries", 2)
        previous_retries = state.get("retry_count", 0)
        collected_errors = []

        for attempt in range(max_retries + 1):
            executor = None

            try:
                if timeout_seconds is None:
                    result = node_function(state)
                else:
                    executor = ThreadPoolExecutor(max_workers=1)
                    future = executor.submit(node_function, state)
                    result = future.result(timeout=timeout_seconds)

                if not isinstance(result, dict):
                    raise TypeError(
                        f"{step_name} must return a dictionary"
                    )

                return {
                    **result,
                    "retry_count": previous_retries + attempt,
                    "errors": collected_errors,
                }

            except TimeoutError:
                collected_errors.append(
                    f"{step_name}, attempt {attempt + 1}: "
                    f"timed out after {timeout_seconds} seconds"
                )

            except Exception as error:
                collected_errors.append(
                    f"{step_name}, attempt {attempt + 1}: {error}"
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


def mark_workflow_failed(state: ResearchState) -> dict:
    """Mark the workflow as failed after all retries are exhausted."""

    return {
        "status": "failed",
        "current_step": "failed",
    }


def route_after_step(
    state: ResearchState,
) -> Literal["continue", "failed"]:
    """Check whether initialization succeeded."""

    if state.get("status") == "failed":
        return "failed"

    return "continue"


@dataclass
class ResearchWorkflowDependencies:
    """External dependencies required by the research workflow."""

    vector_store: BaseVectorStore
    experiment_runner: ExperimentRunner

    extract_review: Callable[
        [dict[str, Any], str], dict[str, Any]
    ]
    extract_hypothesis: Callable[
        [list[dict[str, Any]]], dict[str, Any]
    ]

    dataset_ref: str
    code_or_template_ref: str

    top_k: int = 5
    additional_queries: list[str] | None = None
    parameters: dict[str, Any] | None = None
    resource_limits: dict[str, Any] | None = None
    inline_code: str | None = None
    dataset_version: str = "unspecified"

def run_literature_review(
    state: ResearchState,
    dependencies: ResearchWorkflowDependencies,
) -> dict:
    """Retrieve relevant papers and generate validated literature notes."""

    search_adapter = VectorStoreSearchAdapter(
        dependencies.vector_store
    )

    passages = retrieve_for_research(
        research_question=state["research_question"],
        search_fn=search_adapter.search,
        top_k=dependencies.top_k,
        additional_queries=dependencies.additional_queries,
    )

    if not passages:
        raise ValueError(
            "No relevant evidence found for the research question."
        )

    paper_ids = list(dict.fromkeys(
        passage["paper_id"] for passage in passages
    ))

    literature_adapter = LiteratureReviewerAdapter()

    papers = []
    literature_notes = []

    for paper_id in paper_ids:
        paper = dependencies.vector_store.get_paper(paper_id)

        if paper is None:
            raise ValueError(
                f"Retrieved paper record not found: {paper_id}"
            )

        paper_record = paper_to_record(paper)

        note = literature_adapter.review(
            paper=paper,
            research_question=state["research_question"],
            extract_review=dependencies.extract_review,
        )

        papers.append(paper_record)
        literature_notes.append(note)

    return {
        "papers": papers,
        "literature_notes": literature_notes,
        "current_step": "literature_review_completed",
    }

def run_hypothesis_generation(
    state: ResearchState,
    dependencies: ResearchWorkflowDependencies,
) -> dict:
    """Generate and validate hypotheses from literature findings."""

    literature_notes = state.get("literature_notes", [])

    if not literature_notes:
        raise ValueError(
            "Hypothesis generation requires literature notes."
        )

    adapter = HypothesisGeneratorAdapter()

    hypothesis = adapter.generate(
        literature_notes=literature_notes,
        extract_hypothesis=dependencies.extract_hypothesis,
    )

    return {
        "hypotheses": [hypothesis],
        "current_step": "hypothesis_generation_completed",
    }

def run_experiments(
    state: ResearchState,
    dependencies: ResearchWorkflowDependencies,
) -> dict:
    """Execute experiments for generated hypotheses."""

    hypotheses = state.get("hypotheses", [])

    if not hypotheses:
        raise ValueError(
            "Experiment execution requires at least one hypothesis."
        )

    adapter = ExperimentRunnerAdapter(
        dependencies.experiment_runner
    )

    experiment_results = []

    for hypothesis in hypotheses:
        if hypothesis["status"] != "validated":
            continue

        experiment_id = (
            f"{state['research_id']}-{hypothesis['hypothesis_id']}"
        )

        request = adapter.create_request(
            experiment_id=experiment_id,
            hypothesis=hypothesis,
            dataset_ref=dependencies.dataset_ref,
            code_or_template_ref=dependencies.code_or_template_ref,
            parameters=dependencies.parameters,
            resource_limits=dependencies.resource_limits,
        )

        result = adapter.run(
            request=request,
            inline_code=dependencies.inline_code,
            dataset_version=dependencies.dataset_version,
        )

        experiment_results.append(result)

    if not experiment_results:
        raise ValueError(
            "No experiments were executed. Check hypothesis status."
        )

    return {
        "experiment_results": experiment_results,
        "current_step": "experiments_completed",
    }

def run_critic_evaluation(state: ResearchState) -> dict:
    """Evaluate available experiment results using the Critic Agent."""

    hypotheses = {
        hypothesis["hypothesis_id"]: hypothesis
        for hypothesis in state.get("hypotheses", [])
    }

    experiment_results = state.get("experiment_results", [])

    if not experiment_results:
        return {
            "critic_reports": [],
            "current_step": "critic_evaluation_completed",
        }

    adapter = CriticAgentAdapter()
    critic_reports = []

    for experiment in experiment_results:
        hypothesis = hypotheses.get(experiment["hypothesis_id"])

        if hypothesis is None:
            raise ValueError(
                "No matching hypothesis found for experiment "
                f"{experiment['experiment_id']}."
            )

        report = adapter.evaluate(
            experiment_result=experiment,
            hypothesis=hypothesis,
        )
        critic_reports.append(report)

    return {
        "critic_reports": critic_reports,
        "current_step": "critic_evaluation_completed",
    }


def run_research_synthesis(state: ResearchState) -> dict:
    """Generate the final research report, including evidence gaps."""

    adapter = SynthesisAgentAdapter()
    output = adapter.synthesize(dict(state))

    return {
        "final_report": output.to_markdown(),
        "current_step": "completed",
        "status": "completed",
    }


def build_research_graph(
    dependencies: ResearchWorkflowDependencies | None = None,
    agent_functions: dict[str, Callable[[ResearchState], dict]] | None = None,
):
    """Build either the injected/default workflow or the real dependency workflow."""

    workflow = StateGraph(ResearchState)
    injected = agent_functions or {}

    def default_literature(state: ResearchState) -> dict:
        return {
            "papers": [],
            "literature_notes": [],
            "current_step": "literature_review_completed",
        }

    def default_hypothesis(state: ResearchState) -> dict:
        return {
            "hypotheses": [],
            "current_step": "hypothesis_generation_completed",
        }

    def default_experiments(state: ResearchState) -> dict:
        return {
            "experiment_results": [],
            "current_step": "experiments_completed",
        }

    if dependencies is not None:
        literature_function = lambda state: run_literature_review(
            state, dependencies
        )
        hypothesis_function = lambda state: run_hypothesis_generation(
            state, dependencies
        )
        experiment_function = lambda state: run_experiments(
            state, dependencies
        )
    else:
        literature_function = default_literature
        hypothesis_function = default_hypothesis
        experiment_function = default_experiments

    literature_function = injected.get(
        "literature_review", literature_function
    )
    hypothesis_function = injected.get(
        "hypothesis_generation", hypothesis_function
    )
    experiment_function = injected.get(
        "experiment_execution", experiment_function
    )

    safe_initialize = make_retryable_node(
        initialize_research, "initialize"
    )
    safe_literature = make_retryable_node(
        literature_function, "literature_review"
    )
    safe_hypothesis = make_retryable_node(
        hypothesis_function, "hypothesis_generation"
    )
    safe_experiments = make_retryable_node(
        experiment_function, "experiments"
    )
    safe_critic = make_retryable_node(
        run_critic_evaluation, "critic_evaluation"
    )
    def synthesis_function(state: ResearchState) -> dict:
        result = run_research_synthesis(state)

        # Preserve the existing step name for the real dependency workflow.
        if dependencies is not None:
            result["current_step"] = "synthesis_completed"

        return result

    safe_synthesis = make_retryable_node(
        synthesis_function, "synthesis"
    )

    workflow.add_node("initialize", safe_initialize)
    workflow.add_node("literature_review", safe_literature)
    workflow.add_node("hypothesis_generation", safe_hypothesis)
    workflow.add_node("experiments", safe_experiments)
    workflow.add_node("critic_evaluation", safe_critic)
    workflow.add_node("synthesis", safe_synthesis)
    workflow.add_node("mark_failed", mark_workflow_failed)

    workflow.add_edge(START, "initialize")

    steps = [
        ("initialize", "literature_review"),
        ("literature_review", "hypothesis_generation"),
        ("hypothesis_generation", "experiments"),
        ("experiments", "critic_evaluation"),
        ("critic_evaluation", "synthesis"),
    ]

    for current_step, next_step in steps:
        workflow.add_conditional_edges(
            current_step,
            route_after_step,
            {
                "continue": next_step,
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
