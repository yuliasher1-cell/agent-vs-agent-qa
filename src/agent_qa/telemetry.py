"""Usage & cost metrics -> OpenTelemetry -> Prometheus / Grafana.

Langfuse answers "what happened in THIS conversation". These metrics answer the
questions across many runs: how many tokens and how much money does a test run burn,
which role (agent / tester / judge) spends it, how slow is the agent, how often do its
tool calls fail - per release (clean vs buggy) and per scenario.

Built on agent-telemetry-hook (https://github.com/yuliasher1-cell/agent-telemetry-hook):
after every scenario one run per role is sent over OTLP:

    travel-agent   the agent under test  - tool calls, LLM tokens, time spent answering
    qa-tester      the simulated customer - LLM tokens, time spent
    qa-judge       the judge              - LLM tokens, time spent

Labels on all of them: variant (clean|buggy), scenario, risk, qa_passed, mode.

Off by default, like Langfuse: on when OTEL_EXPORTER_OTLP_ENDPOINT is set (or
--telemetry on) and the package is installed (pip install -e ".[telemetry]"). Telemetry
must never change a test result, so everything here is best-effort.
"""

from __future__ import annotations

import contextvars
import os
import time
from collections import Counter
from contextlib import contextmanager
from typing import Any

ROLE_NAMES = {"agent": "travel-agent", "tester": "qa-tester", "judge": "qa-judge"}

_active: contextvars.ContextVar[ScenarioTelemetry | None] = contextvars.ContextVar(
    "scenario_telemetry", default=None
)


class ScenarioTelemetry:
    """Collects usage for one scenario; emits one run per role when the scenario ends."""

    def __init__(self, run_stats_cls, models: dict[str, str], attrs: dict[str, Any]):
        self._run_stats_cls = run_stats_cls
        self.models = models
        self.attrs = attrs
        self.runs: dict[str, Any] = {}
        self.busy_ns: Counter[str] = Counter()
        self.passed: bool | None = None
        self.error: str | None = None

    def run_for(self, role: str):
        if role not in self.runs:
            self.runs[role] = self._run_stats_cls(
                agent=ROLE_NAMES.get(role, role),
                model=self.models.get(role, "mock"),
                source="agent-vs-agent-qa",
                extra_attrs=dict(self.attrs),
            )
        return self.runs[role]

    def finish(self) -> list[Any]:
        end = time.time_ns()
        for role, run in self.runs.items():
            # duration = time this role actually spent working, not the whole scenario
            run.end_ns = end
            run.start_ns = end - self.busy_ns.get(role, 0)
            if self.passed is not None:
                run.extra_attrs["qa.passed"] = self.passed
            if self.error:
                run.fail(self.error)
            run.emit()
        return list(self.runs.values())


# -- recording API (module level: a no-op when no scenario is being measured) ----------


def record_llm(role: str, model: str, input_tokens: int | None, output_tokens: int | None) -> None:
    if (st := _active.get()) is not None:
        run = st.run_for(role)
        run.model = model
        run.add_usage(input=input_tokens or 0, output=output_tokens or 0)


def record_tool(name: str, result: Any) -> None:
    if (st := _active.get()) is not None:
        ok = not (isinstance(result, dict) and "error" in result)
        st.run_for("agent").add_tool_call(name, ok=ok)


def set_result(passed: bool) -> None:
    if (st := _active.get()) is not None:
        st.passed = passed


@contextmanager
def timed(role: str):
    st = _active.get()
    if st is None:
        yield
        return
    st.run_for(role)
    started = time.monotonic_ns()
    try:
        yield
    finally:
        st.busy_ns[role] += time.monotonic_ns() - started


# -- backends ---------------------------------------------------------------------------


class NoopTelemetry:
    enabled = False

    @contextmanager
    def scenario(self, sc, cfg):
        yield None


class HookTelemetry:
    enabled = True

    def __init__(self) -> None:
        from agent_telemetry import RunStats  # optional dependency

        self._run_stats_cls = RunStats

    @contextmanager
    def scenario(self, sc, cfg):
        from agent_qa.llm import model_for

        modes = {"agent": cfg.agent_mode, "tester": cfg.tester_mode, "judge": cfg.judge_mode}
        models = {
            role: model_for(role) if mode == "llm" else ("proxy" if role == "judge" else "mock")
            for role, mode in modes.items()
        }
        st = ScenarioTelemetry(
            self._run_stats_cls,
            models,
            {"variant": cfg.agent, "scenario": sc.id, "risk": sc.risk, "mode": cfg.agent_mode},
        )
        token = _active.set(st)
        try:
            yield st
        except BaseException as exc:
            st.error = type(exc).__name__
            raise
        finally:
            _active.reset(token)
            try:
                st.finish()
            except Exception as exc:  # never let metrics break a test run
                print(f"warning: telemetry export failed: {exc}")


def make_telemetry(enabled: bool | None = None):
    """enabled=None -> auto: on when OTEL_EXPORTER_OTLP_ENDPOINT is set."""
    if enabled is None:
        enabled = bool(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"))
    if not enabled:
        return NoopTelemetry()
    try:
        return HookTelemetry()
    except ImportError:
        print("warning: agent-telemetry-hook not installed (pip install -e '.[telemetry]'); metrics disabled")
        return NoopTelemetry()
