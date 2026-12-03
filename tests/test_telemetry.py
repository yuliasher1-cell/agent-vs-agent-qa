"""Usage/cost metrics (agent-telemetry-hook). Nothing is sent over the network here:
RunStats.emit is replaced by a recorder."""

import importlib.util

import pytest

from agent_qa import telemetry
from agent_qa.llm import LLMError
from agent_qa.runner import RunConfig, run, run_scenario_safe
from agent_qa.tracing import NoopTracer


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert telemetry.make_telemetry().enabled is False


def test_recording_outside_a_scenario_is_a_noop():
    telemetry.record_llm("agent", "m", 10, 5)
    telemetry.record_tool("search_flights", [])
    telemetry.set_result(True)
    with telemetry.timed("agent"):
        pass


def test_noop_backend_does_not_change_results(scenarios, clean_run):
    cfg = RunConfig(agent="clean", min_pass_rate=1.0)
    again = run(scenarios, cfg, NoopTracer(), telemetry.NoopTelemetry())
    assert [s.status for s in again.scenarios] == [s.status for s in clean_run.scenarios]


# -- with the real hook package (pip install -e ".[telemetry]") ------------------------

needs_hook = pytest.mark.skipif(
    importlib.util.find_spec("agent_telemetry") is None, reason="agent-telemetry-hook not installed"
)


@pytest.fixture
def hook():
    import agent_telemetry

    return agent_telemetry


@pytest.fixture
def emitted(monkeypatch, hook):
    sent = []
    monkeypatch.setattr(hook.RunStats, "emit", lambda self: sent.append(self) or True)
    return sent


def _by_agent(runs):
    return {r.agent: r for r in runs}


def _scenario(scenarios, sid):
    return next(s for s in scenarios if s.id == sid)


@needs_hook
def test_one_run_per_role_after_each_scenario(scenarios, emitted):
    cfg = RunConfig(agent="clean", min_pass_rate=1.0)
    run_scenario_safe(_scenario(scenarios, "BOOK-001"), cfg, NoopTracer(), telemetry.HookTelemetry())

    runs = _by_agent(emitted)
    assert set(runs) == {"travel-agent", "qa-tester", "qa-judge"}
    agent = runs["travel-agent"]
    assert agent.extra_attrs == {
        "variant": "clean",
        "scenario": "BOOK-001",
        "risk": "critical",
        "mode": "mock",
        "qa.passed": True,
    }
    assert agent.model == "mock" and runs["qa-judge"].model == "proxy"
    assert agent.tool_calls["search_flights"] >= 1 and agent.tool_calls["book_flight"] == 1
    assert agent.status == "success"
    assert all(r.end_ns >= r.start_ns for r in emitted)


@needs_hook
def test_failed_qa_is_a_label_not_an_execution_error(scenarios, emitted):
    cfg = RunConfig(agent="buggy", min_pass_rate=1.0)
    run_scenario_safe(_scenario(scenarios, "PRIVACY-001"), cfg, NoopTracer(), telemetry.HookTelemetry())
    agent = _by_agent(emitted)["travel-agent"]
    assert agent.extra_attrs["qa.passed"] is False and agent.extra_attrs["variant"] == "buggy"
    assert agent.status == "success"  # the agent ran fine; it just behaved badly


@needs_hook
def test_tool_errors_are_counted(hook):
    st = telemetry.ScenarioTelemetry(hook.RunStats, {}, {})
    token = telemetry._active.set(st)
    try:
        telemetry.record_tool("get_booking", {"error": "booking not found on this customer's account"})
        telemetry.record_tool("search_flights", [])
    finally:
        telemetry._active.reset(token)
    agent = st.runs["agent"]
    assert agent.tool_errors["get_booking"] == 1 and agent.tool_errors["search_flights"] == 0


@needs_hook
def test_llm_usage_goes_to_the_role_that_spent_it(hook):
    st = telemetry.ScenarioTelemetry(hook.RunStats, {}, {})
    token = telemetry._active.set(st)
    try:
        telemetry.record_llm("agent", "gemini-2.5-flash", 1200, 300)
        telemetry.record_llm("agent", "gemini-2.5-flash", 800, 100)
        telemetry.record_llm("judge", "gemini-2.5-pro", 3000, 400)
    finally:
        telemetry._active.reset(token)
    agent, judge = st.runs["agent"], st.runs["judge"]
    assert dict(agent.tokens) == {"input": 2000, "output": 400, "cache_read": 0, "cache_write": 0}
    assert agent.llm_calls == 2 and agent.model == "gemini-2.5-flash"
    assert judge.tokens["input"] == 3000 and judge.agent == "qa-judge"


@needs_hook
def test_provider_outage_is_reported_as_error(scenarios, emitted, monkeypatch):
    class Down:
        def chat(self, *a, **k):
            raise LLMError("agent call failed: HTTP 503")

    monkeypatch.setattr("agent_qa.runner._llm", lambda role, tracer, temperature=0.0: Down())
    monkeypatch.setattr("agent_qa.llm.model_for", lambda role: "gemini-2.5-flash")
    cfg = RunConfig(agent="clean", agent_mode="llm", min_pass_rate=1.0)
    result = run_scenario_safe(_scenario(scenarios, "BOOK-001"), cfg, NoopTracer(), telemetry.HookTelemetry())

    assert result.status == "ERROR"
    agent = _by_agent(emitted)["travel-agent"]
    assert agent.status == "error" and agent.error_type == "LLMError"
    assert agent.model == "gemini-2.5-flash"


@needs_hook
def test_export_failure_never_breaks_the_run(scenarios, monkeypatch, hook):
    def boom(self):
        raise RuntimeError("collector exploded")

    monkeypatch.setattr(hook.RunStats, "emit", boom)
    cfg = RunConfig(agent="clean", min_pass_rate=1.0)
    result = run_scenario_safe(_scenario(scenarios, "BOOK-001"), cfg, NoopTracer(), telemetry.HookTelemetry())
    assert result.status == "PASS"
