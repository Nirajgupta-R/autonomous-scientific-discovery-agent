from __future__ import annotations

from typing import Any

from backend.agents.critic_agent import run_critic_agent
from backend.schemas import CriticReport as SharedCriticReport


class CriticAgentAdapter:
    """Connect Person 1 Critic Agent with Person 2 shared contracts."""

    @staticmethod
    def evaluate(
        experiment_result: dict[str, Any],
        hypothesis: dict[str, Any],
        unsupported_claims: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run Person 1 scientific evaluation."""

        return run_critic_agent(
            experiment_result=experiment_result,
            hypothesis=hypothesis,
            unsupported_claims=unsupported_claims,
        )

    @staticmethod
    def to_shared_contract(
        report: dict[str, Any],
    ) -> SharedCriticReport:
        """Convert Person 1 report to Person 2 schema."""

        checks = [
            {
                "type": "metrics",
                "assessment": report["metric_assessment"],
            },
            {
                "type": "statistics",
                "assessment": report["statistical_assessment"],
            },
            {
                "type": "leakage",
                "assessment": report["leakage_assessment"],
            },
            {
                "type": "unsupported_claims",
                "claims": report["unsupported_claims"],
            },
        ]

        return SharedCriticReport(
            experiment_id=report["experiment_id"],
            verdict=report["decision"],
            checks=checks,
            statistical_summary={
                "assessment": report["statistical_assessment"],
            },
            warnings=report["reasons"],
            leakage_flags=[
                reason
                for reason in report["reasons"]
                if "leakage" in reason.lower()
            ],
            retry_guidance=(
                "Review the reported issues and correct the experiment."
                if report["decision"] != "pass"
                else ""
            ),
        )
