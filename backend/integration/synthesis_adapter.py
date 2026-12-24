from __future__ import annotations

from typing import Any

from backend.agents.synthesis_agent import build_synthesis_output
from backend.schemas import ResearchReport as SharedResearchReport


class SynthesisAgentAdapter:
    """Connect Person 1 Synthesis Agent with Person 2 report contract."""

    @staticmethod
    def synthesize(state: dict[str, Any]) -> dict[str, Any]:
        """Generate the original validated synthesis output."""

        return build_synthesis_output(state)

    @staticmethod
    def to_shared_contract(
        state: dict[str, Any],
    ) -> SharedResearchReport:
        """Convert synthesis output into Person 2 ResearchReport."""

        output = build_synthesis_output(state)

        sections = {
            "title": output.title,
            "abstract": output.abstract,
            "introduction": output.introduction,
            "methodology": output.methodology,
            "results": output.results,
            "discussion": output.discussion,
            "limitations": output.limitations,
            "references": "\n".join(output.references),
            "full_markdown": output.to_markdown(),
        }

        citation_map = {
            paper_id: f"Paper ID: {paper_id}"
            for paper_id in sorted(
                {
                    paper["paper_id"]
                    for paper in state.get("papers", [])
                }
                | {
                    note["paper_id"]
                    for note in state.get("literature_notes", [])
                }
            )
        }

        critic_reports = {
            report["experiment_id"]: report
            for report in state.get("critic_reports", [])
        }

        experiment_ids = [
            experiment["experiment_id"]
            for experiment in state.get("experiment_results", [])
            if (
                experiment["status"] == "completed"
                and experiment["experiment_id"] in critic_reports
                and critic_reports[experiment["experiment_id"]]["decision"]
                in ("pass", "warning")
            )
        ]

        limitations = [
            line.removeprefix("- ").strip()
            for line in output.limitations.splitlines()
            if line.strip()
        ]

        return SharedResearchReport(
            report_id=output.research_id,
            sections=sections,
            citation_map=citation_map,
            experiment_ids=experiment_ids,
            limitations=limitations,
        )
