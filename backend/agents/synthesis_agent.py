
"""
Synthesis Agent for the Autonomous Scientific Discovery Agent.

Creates a structured scientific report from available, verified
literature notes, hypotheses, experiment results, and critic reports.
"""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.agents.state import ResearchState


class SynthesisOutput(BaseModel):
    """Validated scientific report structure."""

    model_config = ConfigDict(extra="forbid")

    research_id: str = Field(min_length=1)
    research_question: str = Field(min_length=1)
    abstract: str
    introduction: str
    methodology: str
    results: str
    discussion: str
    limitations: str
    references: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render the structured report as Markdown."""
        sections = [
            f"# Scientific Research Report\n\n"
            f"**Research ID:** {self.research_id}\n\n"
            f"**Research Question:** {self.research_question}",
            f"## Abstract\n\n{self.abstract}",
            f"## Introduction\n\n{self.introduction}",
            f"## Methodology\n\n{self.methodology}",
            f"## Results\n\n{self.results}",
            f"## Discussion\n\n{self.discussion}",
            f"## Limitations\n\n{self.limitations}",
            "## References\n\n" + (
                "\n".join(f"- {item}" for item in self.references)
                if self.references else "No references available."
            ),
            "## Evidence Gaps\n\n" + (
                "\n".join(f"- {item}" for item in self.evidence_gaps)
                if self.evidence_gaps else "No additional evidence gaps recorded."
            ),
        ]
        return "\n\n".join(sections)


def _format_evidence(state: ResearchState) -> tuple[list[str], list[str]]:
    """Collect evidence references and source descriptions."""
    references = []
    evidence_descriptions = []

    paper_titles = {
        paper["paper_id"]: paper["title"]
        for paper in state.get("papers", [])
    }

    seen = set()

    for note in state.get("literature_notes", []):
        paper_id = note["paper_id"]
        title = paper_titles.get(paper_id, "Title unavailable")

        for passage in note.get("evidence", []):
            passage_id = passage["passage_id"]
            key = (paper_id, passage_id)

            if key in seen:
                continue

            seen.add(key)
            citation = f"[{paper_id}:{passage_id}]"
            references.append(
                f"{title} — {paper_id}, passage {passage_id}"
            )
            evidence_descriptions.append(
                f"- {passage.get('text', '').strip()} {citation}"
            )

    return references, evidence_descriptions


def _build_introduction(state: ResearchState) -> str:
    """Summarize the research question and available literature."""
    question = state["research_question"]
    notes = state.get("literature_notes", [])

    if not notes:
        return (
            f"This research investigates: {question}\n\n"
            "No literature reviews are available yet. "
            "The research background requires further source collection."
        )

    paragraphs = [f"This research investigates: {question}"]

    for note in notes:
        paragraphs.append(
            f"Paper {note['paper_id']} examined the question using "
            f"{note['methods']}. Its reported findings include: "
            + "; ".join(note.get("findings", []))
        )

    return "\n\n".join(paragraphs)


def _build_methodology(state: ResearchState) -> str:
    """Describe only the methodologies present in the state."""
    hypotheses = state.get("hypotheses", [])

    if not hypotheses:
        return (
            "No validated hypothesis or experiment methodology is "
            "available. A formal methodology has not yet been established."
        )

    sections = []

    for hypothesis in hypotheses:
        sections.append(
            f"Hypothesis {hypothesis['hypothesis_id']}: "
            f"{hypothesis['statement']}\n"
            f"Methodology: {hypothesis['methodology']}\n"
            f"Baseline: {hypothesis['baseline']}\n"
            f"Independent variables: "
            f"{', '.join(hypothesis['independent_variables'])}\n"
            f"Dependent variable: {hypothesis['dependent_variable']}\n"
            f"Evaluation metrics: "
            f"{', '.join(hypothesis['evaluation_metrics'])}\n"
            f"Status: {hypothesis['status']}"
        )

    return "\n\n".join(sections)


def _build_results(state: ResearchState) -> tuple[str, list[str]]:
    """Report experiment results without inventing missing outcomes."""
    experiments = state.get("experiment_results", [])
    gaps = []

    if not experiments:
        gaps.append("No experiment results were provided.")
        return (
            "No experiments have been reported. "
            "Experimental results are not available and no outcome "
            "can be claimed.",
            gaps,
        )

    sections = []

    for experiment in experiments:
        experiment_id = experiment["experiment_id"]
        status = experiment["status"]

        if status != "completed":
            gaps.append(
                f"Experiment {experiment_id} status is '{status}'; "
                "no completed result is available."
            )
            sections.append(
                f"Experiment {experiment_id}: {status}. "
                "No completed experimental result is claimed."
            )
            continue

        metric_text = (
            ", ".join(
                f"{name}={value}"
                for name, value in experiment["metrics"].items()
            )
            if experiment["metrics"]
            else "No metrics reported"
        )

        sections.append(
            f"Experiment {experiment_id}\n"
            f"Summary: {experiment['summary']}\n"
            f"Metrics: {metric_text}\n"
            f"Confidence intervals: "
            f"{experiment['confidence_intervals']}\n"
            f"P-values: {experiment['p_values']}\n"
            f"Effect sizes: {experiment['effect_sizes']}"
        )

    return "\n\n".join(sections), gaps


def _build_discussion(state: ResearchState) -> str:
    """Combine reported findings and critic assessments."""
    parts = []

    for note in state.get("literature_notes", []):
        if note.get("findings"):
            parts.append(
                f"Literature findings from {note['paper_id']}: "
                + "; ".join(note["findings"])
            )

    for report in state.get("critic_reports", []):
        parts.append(
            f"Critic assessment for {report['experiment_id']}: "
            f"{report['decision']}. "
            + (
                "; ".join(report["reasons"])
                if report["reasons"]
                else "No issues were identified by the critic."
            )
        )

    if not parts:
        return (
            "There is insufficient literature or critic information "
            "to support a substantive discussion."
        )

    return "\n\n".join(parts)


def _build_limitations(state: ResearchState, gaps: list[str]) -> str:
    """Collect limitations explicitly present in the research state."""
    limitations = []

    for note in state.get("literature_notes", []):
        for limitation in note.get("limitations", []):
            limitations.append(
                f"Literature limitation ({note['paper_id']}): {limitation}"
            )

    for report in state.get("critic_reports", []):
        for reason in report.get("reasons", []):
            limitations.append(
                f"Critic-identified limitation "
                f"({report['experiment_id']}): {reason}"
            )

    limitations.extend(gaps)

    if not limitations:
        return (
            "No explicit limitations were recorded. "
            "This does not imply that the research has no limitations."
        )

    return "\n".join(f"- {item}" for item in limitations)


def synthesize_research(state: ResearchState) -> SynthesisOutput:
    """
    Build a report using only information already present in ResearchState.

    This deterministic implementation does not call an LLM.
    """
    references, evidence = _format_evidence(state)
    results, gaps = _build_results(state)

    if not state.get("literature_notes"):
        gaps.append("No literature review is available.")

    if not state.get("hypotheses"):
        gaps.append("No research hypotheses are available.")

    abstract_parts = [
        f"This report addresses the research question: "
        f"{state['research_question']}"
    ]

    if evidence:
        abstract_parts.append(
            "The literature review contains the following cited evidence:\n"
            + "\n".join(evidence)
        )
    else:
        abstract_parts.append(
            "No supporting literature evidence is currently available."
        )

    if state.get("experiment_results"):
        abstract_parts.append(
            "Experimental information is summarized in the Results section. "
            "Only completed experiments are treated as completed outcomes."
        )
    else:
        abstract_parts.append(
            "No experimental outcomes are available."
        )

    output = SynthesisOutput(
        research_id=state["research_id"],
        research_question=state["research_question"],
        abstract="\n\n".join(abstract_parts),
        introduction=_build_introduction(state),
        methodology=_build_methodology(state),
        results=results,
        discussion=_build_discussion(state),
        limitations=_build_limitations(state, gaps),
        references=references,
        evidence_gaps=sorted(set(gaps)),
    )

    return output


def run_synthesis_agent(state: ResearchState) -> str:
    """Public entry point returning a complete Markdown report."""
    return synthesize_research(state).to_markdown()
