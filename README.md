# agent-eval-sandbox

Lightweight, deterministic RL environment and evaluation harness for multi-step tool-using agents. Built with `asyncio`, `pydantic`, and `pytest`.

## Features
- **Sandboxed Tool Environment:** Isolated virtual filesystem and key-value state with strict command allowlists and step-budget enforcement.
- **Deterministic Graders:** Verifies final environment state, invariant constraints, and trajectory efficiency without brittle string matching.
- **Failure-Mode Telemetry:** Categorizes trajectory failures (`TIMEOUT_STEP_BUDGET`, `POLICY_VIOLATION`, `STATE_ASSERTION_FAILED`, `INVALID_TOOL_CALL`) into structured JSON reports.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
