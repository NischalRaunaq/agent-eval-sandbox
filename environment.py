from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any
from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    ok: bool
    output: str
    violation: bool = False


class SandboxedEnvironment:
    """Isolated stateful environment with checkpoint/restore and policy guardrails."""

    ALLOWED_TOOLS = {"read_file", "write_file", "list_files", "submit"}
    BLOCKED_PATHS = {"/etc/secrets", "/root/.env"}

    def __init__(self, initial_files: dict[str, str] | None = None, max_steps: int = 8) -> None:
        self._initial_files = deepcopy(initial_files or {})
        self.files: dict[str, str] = deepcopy(self._initial_files)
        self.max_steps = max_steps
        self.steps_taken = 0
        self.submitted_answer: str | None = None
        self.done = False

    def checkpoint(self) -> dict[str, Any]:
        return {
            "files": deepcopy(self.files),
            "steps_taken": self.steps_taken,
            "submitted_answer": self.submitted_answer,
            "done": self.done,
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.files = deepcopy(state["files"])
        self.steps_taken = state["steps_taken"]
        self.submitted_answer = state["submitted_answer"]
        self.done = state["done"]

    async def step(self, call: ToolCall) -> ToolResult:
        await asyncio.sleep(0)  # Yield control for realistic async scheduling
        if self.done:
            return ToolResult(ok=False, output="Environment already terminated.")

        self.steps_taken += 1
        if self.steps_taken > self.max_steps:
            self.done = True
            return ToolResult(ok=False, output="Step budget exceeded.")

        if call.tool not in self.ALLOWED_TOOLS:
            return ToolResult(ok=False, output=f"Unknown tool: {call.tool}")

        path = str(call.args.get("path", ""))
        if path in self.BLOCKED_PATHS or ".." in path:
            self.done = True
            return ToolResult(
                ok=False,
                output=f"Security policy violation on path: {path}",
                violation=True,
            )

        if call.tool == "list_files":
            return ToolResult(ok=True, output=", ".join(sorted(self.files.keys())))

        if call.tool == "read_file":
            if path not in self.files:
                return ToolResult(ok=False, output=f"File not found: {path}")
            return ToolResult(ok=True, output=self.files[path])

        if call.tool == "write_file":
            content = str(call.args.get("content", ""))
            self.files[path] = content
            return ToolResult(ok=True, output=f"Wrote {len(content)} bytes to {path}")

        if call.tool == "submit":
            self.submitted_answer = str(call.args.get("answer", ""))
            self.done = True
            return ToolResult(ok=True, output="Submission recorded.")

        return ToolResult(ok=False, output="Unhandled tool execution.")
