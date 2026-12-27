from __future__ import annotations

from typing import Any

from backend.agents.state import ExperimentResult as AgentExperimentResult
from backend.schemas import (
    ExperimentRequest as SharedExperimentRequest,
)
from backend.execution.experiment_runner import ExperimentRunner


class ExperimentRunnerAdapter:
    """Connect Person 1 hypotheses with Person 2 experiment execution."""

    def __init__(self, runner: ExperimentRunner) -> None:
        self.runner = runner

    @staticmethod
    def create_request(
        experiment_id: str,
        hypothesis: dict[str, Any],
        dataset_ref: str,
        code_or_template_ref: str,
        parameters: dict[str, Any] | None = None,
        resource_limits: dict[str, Any] | None = None,
    ) -> SharedExperimentRequest:
        """Build Person 2 request from a validated Person 1 hypothesis."""

        return SharedExperimentRequest(
            experiment_id=experiment_id,
            hypothesis_id=hypothesis["hypothesis_id"],
            dataset_ref=dataset_ref,
            code_or_template_ref=code_or_template_ref,
            parameters=parameters or {},
            resource_limits=resource_limits or {},
        )

    @staticmethod
    def to_agent_result(result: Any) -> AgentExperimentResult:
        """Convert Person 2 execution result to Person 1 state format."""

        status_mapping = {
            "succeeded": "completed",
            "failed": "failed",
            "timeout": "failed",
            "rejected": "failed",
        }

        source_status = result.status
        if source_status not in status_mapping:
            raise ValueError(
                f"Unsupported experiment result status: {source_status}"
            )

        details = [
            value
            for value in (
                result.error_message,
                result.stdout,
                result.stderr,
            )
            if value
        ]

        return {
            "experiment_id": result.experiment_id,
            "hypothesis_id": getattr(result, "hypothesis_id", None) or "",
            "status": status_mapping[source_status],
            "metrics": result.metrics or {},
            "confidence_intervals": {},
            "p_values": {},
            "effect_sizes": {},
            "leakage_flags": [],
            "summary": "\n".join(details) or (
                f"Experiment execution status: {source_status}"
            ),
        }

    def run(
        self,
        request: SharedExperimentRequest,
        inline_code: str | None = None,
        dataset_version: str = "unspecified",
    ) -> AgentExperimentResult:
        """Execute experiment and return Person 1 result format."""

        result = self.runner.run(
            request=request,
            inline_code=inline_code,
            dataset_version=dataset_version,
        )

        agent_result = self.to_agent_result(result)
        agent_result["hypothesis_id"] = request.hypothesis_id

        return agent_result
