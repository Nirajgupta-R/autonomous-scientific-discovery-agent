from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.agents.state import ResearchState


class SynthesisOutput(BaseModel):
    research_id: str
    research_question: str
    title: str
    abstract: str
    introduction: str
    methodology: str
    results: str
    discussion: str
    limitations: str
    references: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Convert the structured research report into Markdown."""

        references_text = (
            "\n".join(f"- {item}" for item in self.references)
            if self.references
            else "- No references available."
        )

        gaps_text = (
            "\n".join(f"- {item}" for item in self.evidence_gaps)
            if self.evidence_gaps
            else "- No major evidence gaps identified."
        )

        return f"""# {self.title}

## Abstract
{self.abstract}

## Introduction
{self.introduction}

## Methodology
{self.methodology}

## Results
{self.results}

## Discussion
{self.discussion}

## Limitations
{self.limitations}

## References
{references_text}

## Evidence Gaps
{gaps_text}
"""


def _clean(value: Any) -> str:
    """Convert a value into safe readable text."""

    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        return "; ".join(_clean(item) for item in value if item is not None)

    if isinstance(value, dict):
        return "; ".join(
            f"{key}: {_clean(item)}"
            for key, item in value.items()
        )

    return str(value).strip()


def _get_evidence_citations(state: ResearchState) -> list[str]:
    """Collect citation identifiers from literature evidence."""

    citations = []

    for note in state.get("literature_notes", []):
        paper_id = note.get("paper_id")

        for evidence in note.get("evidence", []):
            evidence_paper_id = evidence.get("paper_id") or paper_id
            passage_id = evidence.get("passage_id")

            if evidence_paper_id and passage_id:
                citation = f"[{evidence_paper_id}:{passage_id}]"

                if citation not in citations:
                    citations.append(citation)

    return citations


def _get_critic_reports(state: ResearchState) -> dict[str, dict[str, Any]]:
    """Index critic reports by experiment ID."""

    return {
        report["experiment_id"]: report
        for report in state.get("critic_reports", [])
        if report.get("experiment_id")
    }


def build_synthesis_output(state: ResearchState) -> SynthesisOutput:
    """Build a structured research report from the shared research state."""

    research_id = _clean(state.get("research_id")) or "unknown"
    research_question = (
        _clean(state.get("research_question"))
        or "No research question provided."
    )

    papers = state.get("papers", [])
    notes = state.get("literature_notes", [])
    hypotheses = state.get("hypotheses", [])
    experiments = state.get("experiment_results", [])
    critic_reports = _get_critic_reports(state)

    evidence_gaps: list[str] = []
    citations = _get_evidence_citations(state)

    # Introduction
    introduction_parts = [
        f"This research investigates the following question: {research_question}"
    ]

    for note in notes:
        paper_id = _clean(note.get("paper_id"))
        findings = _clean(note.get("findings"))
        methods = _clean(note.get("methods"))

        if findings:
            introduction_parts.append(
                f"Literature findings from {paper_id or 'an available source'}: "
                f"{findings}"
            )

        if methods:
            introduction_parts.append(f"Reported methods: {methods}")

    if not notes:
        introduction_parts.append(
            "No literature notes were available to establish a detailed "
            "research background."
        )
        evidence_gaps.append("No literature notes are available.")

    introduction = "\n\n".join(introduction_parts)

    # Methodology
    methodology_parts = []

    for hypothesis in hypotheses:
        if hypothesis.get("status") != "validated":
            continue

        statement = _clean(hypothesis.get("statement"))
        method = _clean(hypothesis.get("methodology"))
        baseline = _clean(hypothesis.get("baseline"))
        metrics = _clean(hypothesis.get("evaluation_metrics"))

        if statement:
            methodology_parts.append(f"Hypothesis: {statement}")
        if method:
            methodology_parts.append(f"Methodology: {method}")
        if baseline:
            methodology_parts.append(f"Baseline: {baseline}")
        if metrics:
            methodology_parts.append(f"Evaluation metrics: {metrics}")

    if not methodology_parts:
        methodology_parts.append(
            "No validated hypotheses or experimental methodology "
            "were available."
        )
        evidence_gaps.append("No validated hypotheses are available.")

    methodology = "\n\n".join(methodology_parts)

    # Results
    result_parts = []
    completed_count = 0
    not_run_count = 0

    for experiment in experiments:
        experiment_id = _clean(experiment.get("experiment_id")) or "unknown"
        status = _clean(experiment.get("status")) or "unknown"
        critic = critic_reports.get(experiment_id)

        # Failed experiments must not appear in the Results section.
        # Their failure is still recorded as an evidence gap.
        if status == "failed":
            evidence_gaps.append(
                f"Experiment {experiment_id} failed and was excluded from results."
            )
            continue

        decision = _clean(critic.get("decision")).lower() if critic else ""

        result_parts.append(
            f"Experiment {experiment_id} (status: {status})."
        )

        if status == "completed":
            completed_count += 1

            summary = _clean(experiment.get("summary"))
            metrics = experiment.get("metrics", {})
            confidence_intervals = experiment.get(
                "confidence_intervals", {}
            )
            p_values = experiment.get("p_values", {})
            effect_sizes = experiment.get("effect_sizes", {})

            if summary:
                result_parts.append(f"Summary: {summary}")

            if metrics:
                result_parts.append(f"Metrics: {_clean(metrics)}")

            if confidence_intervals:
                result_parts.append(
                    f"Confidence intervals: {_clean(confidence_intervals)}"
                )

            if p_values:
                result_parts.append(f"P-values: {_clean(p_values)}")

            if effect_sizes:
                result_parts.append(f"Effect sizes: {_clean(effect_sizes)}")

            leakage_flags = experiment.get("leakage_flags", [])
            if leakage_flags:
                result_parts.append(
                    f"Leakage flags: {_clean(leakage_flags)}"
                )

            if critic is None:
                result_parts.append(
                    "Review status: Not reviewed by the Critic Agent. "
                    "This result is reported but is not verified."
                )
                evidence_gaps.append(
                    f"Experiment {experiment_id} has no Critic Report."
                )

            elif decision == "fail":
                result_parts.append(
                    "Review status: Critic decision is fail. "
                    "This result is not accepted as a successful finding."
                )
                evidence_gaps.append(
                    f"Experiment {experiment_id} failed Critic review."
                )

            elif decision in ("pass", "warning"):
                result_parts.append(
                    f"Critic review decision: {decision}. "
                    "The completed result passed the required review "
                    "or received a warning."
                )

            else:
                result_parts.append(
                    "Review status: Critic decision is not recognized. "
                    "This result is not considered verified."
                )
                evidence_gaps.append(
                    f"Experiment {experiment_id} has an unclear "
                    "Critic review decision."
                )

        elif status == "not_run":
            not_run_count += 1
            result_parts.append(
                "No completed experimental result is claimed. "
                "This experiment was not executed."
            )

        else:
            summary = _clean(experiment.get("summary"))
            if summary:
                result_parts.append(f"Details: {summary}")

            result_parts.append(
                "This experiment is not reported as a completed finding."
            )

    if not experiments:
        results = "No experiments have been reported."
        evidence_gaps.append(
            "No experiment results were provided for evaluation."
        )
    else:
        results = "\n\n".join(result_parts)

        if not completed_count:
            results += (
                "\n\nNo completed experimental result is claimed."
            )
            evidence_gaps.append(
                "No experiment results have been completed."
            )

        if not_run_count:
            evidence_gaps.append(
                f"{not_run_count} experiment(s) have not been executed."
            )

    # Discussion
    discussion_parts = [
        "The findings must be interpreted in the context of the "
        "available literature, hypotheses, experiment results, "
        "and their validation status."
    ]

    if completed_count:
        discussion_parts.append(
            f"A total of {completed_count} completed experiment(s) "
            "were reported. Results without an acceptable Critic "
            "review are not treated as verified findings."
        )
    else:
        discussion_parts.append(
            "There are no completed experimental results available "
            "to support a conclusion."
        )

    if citations:
        discussion_parts.append(
            "Literature evidence citations are included in the abstract "
            "and reference list."
        )

    discussion = "\n\n".join(discussion_parts)

    # Limitations
    limitation_items = []

    for note in notes:
        for limitation in note.get("limitations", []):
            text = _clean(limitation)
            if text and text not in limitation_items:
                limitation_items.append(text)

    if not experiments:
        limitation_items.append(
            "No experimental results are available."
        )

    if any(
        experiment.get("status") == "completed"
        and (
            experiment.get("experiment_id") not in critic_reports
            or _clean(
                critic_reports.get(
                    experiment.get("experiment_id"), {}
                ).get("decision")
            ).lower() not in ("pass", "warning")
        )
        for experiment in experiments
    ):
        limitation_items.append(
            "Some completed experiments have not passed an acceptable "
            "Critic review."
        )

    if not limitation_items:
        limitation_items.append(
            "The conclusions are limited by the evidence available "
            "in the current research state."
        )

    limitations = "\n".join(
        f"- {item}" for item in limitation_items
    )

    # References
    references = []

    for paper in papers:
        paper_id = _clean(paper.get("paper_id"))
        title = _clean(paper.get("title"))
        source = _clean(paper.get("source"))
        url = _clean(paper.get("url"))

        if paper_id:
            reference = f"Paper ID: {paper_id}"

            if title:
                reference += f" | Title: {title}"
            if source:
                reference += f" | Source: {source}"
            if url:
                reference += f" | URL: {url}"

            references.append(reference)

    for note in notes:
        paper_id = _clean(note.get("paper_id"))
        if paper_id and not any(
            paper_id in reference for reference in references
        ):
            references.append(f"Paper ID: {paper_id}")

    # Abstract
    abstract_parts = [
        f"This report investigates: {research_question}",
        f"It incorporates {len(notes)} literature note(s), "
        f"{len(hypotheses)} hypothesis/hypotheses, and "
        f"{completed_count} completed experiment(s).",
    ]

    if citations:
        abstract_parts.append(
            "Supporting evidence citations: " + " ".join(citations)
        )

    if not experiments:
        abstract_parts.append(
            "No experimental results are currently available."
        )

    abstract = " ".join(abstract_parts)

    title = f"Scientific Research Report: {research_question}"

    return SynthesisOutput(
        research_id=research_id,
        research_question=research_question,
        title=title,
        abstract=abstract,
        introduction=introduction,
        methodology=methodology,
        results=results,
        discussion=discussion,
        limitations=limitations,
        references=references,
        evidence_gaps=evidence_gaps,
    )


def synthesize_research(state: ResearchState) -> SynthesisOutput:
    """Return the structured synthesis output."""

    return build_synthesis_output(state)


def run_synthesis_agent(state: ResearchState) -> str:
    """Run the synthesis agent and return its Markdown report."""

    output = build_synthesis_output(state)
    return output.to_markdown()
