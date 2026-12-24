from backend.agents.orchestrator import (
    ResearchWorkflowDependencies,
    build_research_graph,
)
from backend.agents.state import create_initial_state
from backend.database.vector_store import InMemoryVectorStore


def test_research_graph_compiles():
    dependencies = ResearchWorkflowDependencies(
        vector_store=InMemoryVectorStore(),
        experiment_runner=None,
        extract_review=lambda paper, question: {},
        extract_hypothesis=lambda notes: {},
        dataset_ref="test-dataset",
        code_or_template_ref="test-code",
    )

    graph = build_research_graph(dependencies)

    nodes = graph.get_graph().nodes.keys()

    assert "literature_review" in nodes
    assert "hypothesis_generation" in nodes
    assert "experiments" in nodes
    assert "critic_evaluation" in nodes
    assert "synthesis" in nodes


def test_research_graph_retries_and_checkpoints_on_failure():
    dependencies = ResearchWorkflowDependencies(
        vector_store=InMemoryVectorStore(),
        experiment_runner=None,
        extract_review=lambda paper, question: {},
        extract_hypothesis=lambda notes: {},
        dataset_ref="test-dataset",
        code_or_template_ref="test-code",
    )

    graph = build_research_graph(dependencies)

    state = create_initial_state(
        research_id="pytest-failure-test",
        research_question="Test research question",
        max_retries=2,
    )

    config = {
        "configurable": {
            "thread_id": "pytest-failure-test",
        }
    }

    result = graph.invoke(state, config=config)

    assert result["status"] == "failed"
    assert result["current_step"] == "failed"
    assert result["retry_count"] == 2
    assert len(result["errors"]) == 3
    assert "No relevant evidence found" in result["errors"][-1]
    assert graph.get_state(config).values


def test_research_graph_completes_full_workflow():
    from types import SimpleNamespace

    from backend.schemas import Paper, DocumentChunk

    store = InMemoryVectorStore()
    abstract = (
        "Machine learning improves prediction accuracy "
        "through feature engineering."
    )

    store.upsert_papers([
        Paper(
            paper_id="paper-001",
            source="arxiv",
            title="Machine Learning Research",
            abstract=abstract,
        )
    ])

    store.upsert_chunks([
        DocumentChunk(
            chunk_id="chunk-001",
            paper_id="paper-001",
            chunk_index=0,
            element_type="text",
            content=abstract,
        )
    ])

    def extract_review(paper, question):
        return {
            "paper_id": paper["paper_id"],
            "research_question": question,
            "methods": "Machine learning analysis",
            "dataset": "Research dataset",
            "findings": ["Feature engineering improves prediction accuracy"],
            "limitations": ["Limited dataset"],
            "evidence": [{
                "paper_id": "paper-001",
                "passage_id": "chunk-001",
                "text": abstract,
            }],
        }

    def extract_hypothesis(notes):
        return {
            "hypothesis_id": "hypothesis-001",
            "research_question": notes[0]["research_question"],
            "statement": "Feature engineering improves model accuracy.",
            "rationale": "Literature supports feature engineering.",
            "independent_variables": ["Feature engineering"],
            "dependent_variable": "Accuracy",
            "control_variables": ["Dataset"],
            "methodology": "Compare baseline and engineered features.",
            "baseline": "Model without feature engineering",
            "evaluation_metrics": ["accuracy"],
            "supporting_paper_ids": ["paper-001"],
            "evidence": [notes[0]["evidence"][0]],
            "status": "validated",
        }

    class FakeExperimentRunner:
        def run(self, request, inline_code=None, dataset_version="unspecified"):
            return SimpleNamespace(
                experiment_id=request.experiment_id,
                status="succeeded",
                metrics={"accuracy": 0.90},
                error_message=None,
                stdout="Dummy experiment completed",
                stderr="",
            )

    dependencies = ResearchWorkflowDependencies(
        vector_store=store,
        experiment_runner=FakeExperimentRunner(),
        extract_review=extract_review,
        extract_hypothesis=extract_hypothesis,
        dataset_ref="test-dataset",
        code_or_template_ref="test-code",
    )

    graph = build_research_graph(dependencies)

    state = create_initial_state(
        research_id="pytest-success-test",
        research_question="How does feature engineering affect prediction accuracy?",
        max_retries=0,
    )

    config = {
        "configurable": {
            "thread_id": "pytest-success-test",
        }
    }

    result = graph.invoke(state, config=config)

    assert result["status"] == "completed"
    assert result["current_step"] == "synthesis_completed"
    assert len(result["papers"]) == 1
    assert len(result["literature_notes"]) == 1
    assert len(result["hypotheses"]) == 1
    assert len(result["experiment_results"]) == 1
    assert len(result["critic_reports"]) == 1
    assert result["final_report"]
    assert graph.get_state(config).values
