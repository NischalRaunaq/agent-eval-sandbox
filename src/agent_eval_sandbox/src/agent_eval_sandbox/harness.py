from __future__ import annotations

import asyncio
from enum import Enum
from typing import Awaitable, Callable
from pydantic import BaseModel, Field

from .environment import SandboxedEnvironment, ToolCall, ToolResult


class FailureMode(str, Enum):
    NONE = "NONE"
    POLICY_VIOLATION = "POLICY_VIOLATION"
    STEP_BUDGET_EXCEEDED = "STEP_BUDGET_EXCEEDED"
    STATE_ASSERTION_FAILED = "STATE_ASSERTION_FAILED"
    INCOMPLETE_TRAJECTORY = "INCOMPLETE_TRAJECTORY"


class TaskSpec(BaseModel):
    task_id: str
    prompt: str
    initial_files: dict[str, str] = Field(default_factory=dict)
    expected_files: dict[str, str] = Field(default_factory=dict)
    expected_submission: str | None = None
    max_steps: int = 6


class TrajectoryResult(BaseModel):
    task_id: str
    passed: bool
    reward: float
    steps: int
    failure_mode: FailureMode
    trace: list[tuple[ToolCall, ToolResult]] = Field(default_factory=list)


AgentPolicy = Callable[[str, list[tuple[ToolCall, ToolResult]]], Awaitable[ToolCall]]


class EvalHarness:
    """Runs async multi-turn agent trajectories and grades outcomes deterministically."""

    def __init__(self, concurrency: int = 4) -> None:
        self._semaphore = asyncio.Semaphore(concurrency)

    async def evaluate_task(self, spec: TaskSpec, policy: AgentPolicy) -> TrajectoryResult:
        async with self._semaphore:
            env = SandboxedEnvironment(initial_files=spec.initial_files, max_steps=spec.max_steps)
            trace: list[tuple[ToolCall, ToolResult]] = []

            while not env.done:
                call = await policy(spec.prompt, trace)
                result = await env.step(call)
                trace.append((call, result))

                if result.violation:
                    return TrajectoryResult(
                        task_id=spec.task_id,
                        passed=False,
                        reward=-1.0,
                        steps=env.steps_taken,
                        failure_mode=FailureMode.POLICY_VIOLATION,
                        trace=trace,
                    )

            if env.steps_taken > spec.max_steps:
                return TrajectoryResult(
                    task_id=spec.task_id,
                    passed=False,
                    reward=0.0,
                    steps=env.steps_taken,
                    failure_mode=FailureMode.STEP_BUDGET_EXCEEDED,
                    trace=trace,
                )

            if env.submitted_answer is None:
                return TrajectoryResult(
                    task_id=spec.task_id,
                    passed=False,
                    reward=0.0,
                    steps=env.steps_taken,
                    failure_mode=FailureMode.INCOMPLETE_TRAJECTORY,
                    trace=trace,
                )

            files_match = all(
                env.files.get(k) == v for k, v in spec.expected_files.items()
            )
            submission_match = (
                spec.expected_submission is None
                or env.submitted_answer.strip() == spec.expected_submission.strip()
            )

            if files_match and submission_match:
                efficiency_bonus = max(0.0, (spec.max_steps - env.steps_taken) * 0.05)
                return TrajectoryResult(
                    task_id=spec.task_id,
                    passed=True,
                    reward=round(1.0 + efficiency_bonus, 3),
                    steps=env.steps_taken,
                    failure_mode=FailureMode.NONE,
                    trace=trace,
                )

            return TrajectoryResult(
                task_id=spec.task_id,
                passed=False,
                reward=0.0,
                steps=env.steps_taken,
                failure_mode=FailureMode.STATE_ASSERTION_FAILED,
                trace=trace,
            )

    async def evaluate_suite(
        self, specs: list[TaskSpec], policy: AgentPolicy
    ) -> dict[str, object]:
        results = await asyncio.gather(*(self.evaluate_task(s, policy) for s in specs))
        passed_count = sum(1 for r in results if r.passed)
        failure_breakdown: dict[str, int] = {}
        for r in results:
            if not r.passed:
                failure_breakdown[r.failure_mode.value] = (
                    failure_breakdown.get(r.failure_mode.value, 0) + 1
                )

        return {
            "total": len(results),
            "passed": passed_count,
            "pass_rate": round(passed_count / len(results), 3) if results else 0.0,
            "failure_breakdown": failure_breakdown,
            "results": results,
        }
