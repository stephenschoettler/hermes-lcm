"""Tests for host capability detection before registering lcm_* tools."""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml


EXPECTED_LCM_TOOLS = {
    "lcm_grep",
    "lcm_recall",
    "lcm_query_state",
    "lcm_compute",
    "lcm_compile_evidence",
    "lcm_evidence_pack",
    "lcm_retrieve",
    "lcm_recent",
    "lcm_load_session",
    "lcm_describe",
    "lcm_expand",
    "lcm_expand_query",
    "lcm_status",
    "lcm_inspect",
    "lcm_doctor",
}

EXPECTED_LCM_HOOKS = {
    "pre_llm_call",
    "post_llm_call",
    "subagent_start",
    "subagent_stop",
}


DEFAULT_LCM_TOOLS = EXPECTED_LCM_TOOLS - {"lcm_query_state", "lcm_retrieve"}


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LCM_ASSERTIONS_ENABLED", "false")
    monkeypatch.setenv("LCM_ADAPTIVE_RETRIEVAL_ENABLED", "false")


def _load_plugin_module(name: str):
    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        name, str(repo_root / "__init__.py"), submodule_search_locations=[str(repo_root)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_manifest_matches_registered_catalog_capabilities(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parent.parent
    manifest = yaml.safe_load((repo_root / "plugin.yaml").read_text(encoding="utf-8"))
    assert set(manifest["provides_tools"]) == EXPECTED_LCM_TOOLS
    assert set(manifest["provides_hooks"]) == EXPECTED_LCM_HOOKS

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    module = _load_plugin_module("hermes_lcm_catalog_capabilities")
    registered_tools = {}
    registered_hooks = {}

    class _Ctx:
        def register_context_engine(self, engine):
            self.engine = engine

        def register_tool(self, name, **kwargs):
            registered_tools[name] = kwargs

        def register_hook(self, name, callback):
            registered_hooks[name] = callback

    ctx = _Ctx()
    module.register(ctx)
    try:
        assert set(registered_tools) == EXPECTED_LCM_TOOLS
        assert set(registered_hooks) == EXPECTED_LCM_HOOKS
        assert all(call["check_fn"]() is False for call in registered_tools.values())
    finally:
        ctx.engine.shutdown()


class TestHostCapabilityDetection:
    """Verify explicit host capability detection for registered lcm_* tools."""

    def test_returns_false_when_ctx_lacks_capability(self):
        module = _load_plugin_module("hermes_lcm_cap_no_attr")

        class _Ctx:
            pass

        assert module._host_forwards_registered_tool_messages(_Ctx()) is False

    def test_returns_false_when_capability_is_false(self):
        module = _load_plugin_module("hermes_lcm_cap_false")

        class _Ctx:
            context_engine_tool_handlers_receive_messages = False

        assert module._host_forwards_registered_tool_messages(_Ctx()) is False

    def test_returns_true_when_capability_is_true(self):
        module = _load_plugin_module("hermes_lcm_cap_true")

        class _Ctx:
            context_engine_tool_handlers_receive_messages = True

        assert module._host_forwards_registered_tool_messages(_Ctx()) is True

    def test_supports_callable_capability(self):
        module = _load_plugin_module("hermes_lcm_cap_callable")

        class _Ctx:
            def context_engine_tool_handlers_receive_messages(self):
                return True

        assert module._host_forwards_registered_tool_messages(_Ctx()) is True

    def test_callable_capability_failure_fails_closed(self):
        module = _load_plugin_module("hermes_lcm_cap_callable_raises")

        class _Ctx:
            def context_engine_tool_handlers_receive_messages(self):
                raise RuntimeError("host capability unavailable")

        assert module._host_forwards_registered_tool_messages(_Ctx()) is False


class TestRegistrationGating:
    """Verify registry declarations cannot shadow native message-aware routing."""

    def test_declares_unavailable_registry_tools_without_message_forwarding(self):
        module = _load_plugin_module("hermes_lcm_gating_skip")
        registered_tools = {}

        class _CtxNoForwarding:
            def __init__(self):
                self.engine = None

            def register_context_engine(self, engine):
                self.engine = engine

            def register_tool(
                self, name, toolset, schema, handler, check_fn=None,
                description="", emoji="",
            ):
                registered_tools[name] = check_fn

        ctx = _CtxNoForwarding()
        module.register(ctx)

        assert ctx.engine is not None
        assert ctx.engine.name == "lcm"
        assert set(registered_tools) == EXPECTED_LCM_TOOLS
        assert all(check_fn() is False for check_fn in registered_tools.values())
        assert DEFAULT_LCM_TOOLS.issubset(
            {schema["name"] for schema in ctx.engine.get_tool_schemas()}
        )

    def test_registers_tools_when_host_explicitly_supports_message_forwarding(self):
        module = _load_plugin_module("hermes_lcm_gating_register")
        registered_tools = {}

        class _CtxWithForwarding:
            context_engine_tool_handlers_receive_messages = True

            def __init__(self):
                self.engine = None

            def register_context_engine(self, engine):
                self.engine = engine

            def register_tool(
                self, name, toolset, schema, handler, check_fn=None,
                description="", emoji="",
            ):
                registered_tools[name] = check_fn

        ctx = _CtxWithForwarding()
        module.register(ctx)

        assert ctx.engine is not None
        assert set(registered_tools) == DEFAULT_LCM_TOOLS
        assert all(check_fn() is True for check_fn in registered_tools.values())

    def test_existing_context_engine_path_still_loads_without_register_tool(self):
        module = _load_plugin_module("hermes_lcm_gating_no_register_tool")

        class _Ctx:
            def __init__(self):
                self.engine = None

            def register_context_engine(self, engine):
                self.engine = engine

        ctx = _Ctx()
        module.register(ctx)
        assert ctx.engine is not None
        assert ctx.engine.name == "lcm"


class TestHermesAgentRegression:
    """Regression: Hermes Agent-shaped hosts must not shadow native LCM routing."""

    def test_hermes_agent_shaped_host_uses_context_engine_path(self):
        module = _load_plugin_module("hermes_lcm_hermes_agent_regression")
        registered_via_tool = {}
        registered_via_engine = []

        class _HermesAgentCtx:
            def __init__(self):
                self.engine = None

            def register_context_engine(self, engine):
                self.engine = engine
                registered_via_engine.extend(
                    s["name"] for s in engine.get_tool_schemas()
                )

            def register_tool(
                self, name, toolset, schema, handler, check_fn=None,
                description="", emoji="",
            ):
                registered_via_tool[name] = check_fn

        ctx = _HermesAgentCtx()
        module.register(ctx)

        assert ctx.engine is not None
        assert set(registered_via_tool) == EXPECTED_LCM_TOOLS
        assert all(check_fn() is False for check_fn in registered_via_tool.values())
        assert set(registered_via_engine) == DEFAULT_LCM_TOOLS

    def test_messages_forwarded_through_context_engine_path(self):
        module = _load_plugin_module("hermes_lcm_messages_forward_regression")

        class _HermesAgentCtx:
            def __init__(self):
                self.engine = None
                self.registry_checks = {}

            def register_context_engine(self, engine):
                self.engine = engine

            def register_tool(
                self, name, toolset, schema, handler, check_fn=None,
                description="", emoji="",
            ):
                self.registry_checks[name] = check_fn

        ctx = _HermesAgentCtx()
        module.register(ctx)
        assert ctx.engine is not None
        assert set(ctx.registry_checks) == EXPECTED_LCM_TOOLS
        assert all(check_fn() is False for check_fn in ctx.registry_checks.values())

        test_messages = [{"role": "user", "content": "test context"}]
        result = ctx.engine.handle_tool_call(
            "lcm_status", {}, messages=test_messages
        )

        assert isinstance(result, str)
        assert len(result) > 0


@pytest.mark.parametrize("assertions_enabled", [False, True])
@pytest.mark.parametrize("adaptive_enabled", [False, True])
def test_feature_gates_match_both_paths_and_preserve_schema_bytes(
    assertions_enabled, adaptive_enabled, monkeypatch,
):
    import json

    module = _load_plugin_module("hermes_lcm_feature_gates")
    monkeypatch.setenv("LCM_ASSERTIONS_ENABLED", str(assertions_enabled))
    monkeypatch.setenv("LCM_ADAPTIVE_RETRIEVAL_ENABLED", str(adaptive_enabled))
    registered = []

    class Ctx:
        context_engine_tool_handlers_receive_messages = True

        def register_context_engine(self, engine):
            self.engine = engine
            # Neither exposure path may re-read env after config resolution.
            monkeypatch.setenv("LCM_ASSERTIONS_ENABLED", str(not assertions_enabled))
            monkeypatch.setenv("LCM_ADAPTIVE_RETRIEVAL_ENABLED", str(not adaptive_enabled))

        def register_tool(self, *, schema, **kwargs):
            registered.append(schema)

    ctx = Ctx()
    module.register(ctx)
    try:
        schemas = sys.modules[f"{module.__name__}.schemas"]
        # Original public order, independent of the shared gate implementation.
        original = [getattr(schemas, name) for name in (
            "LCM_GREP", "LCM_RECALL", "LCM_QUERY_STATE", "LCM_COMPUTE",
            "LCM_COMPILE_EVIDENCE", "LCM_EVIDENCE_PACK", "LCM_RETRIEVE",
            "LCM_RECENT", "LCM_LOAD_SESSION", "LCM_DESCRIBE", "LCM_EXPAND",
            "LCM_EXPAND_QUERY", "LCM_STATUS", "LCM_INSPECT", "LCM_DOCTOR",
        )]
        hidden = set()
        if not assertions_enabled:
            hidden.add("lcm_query_state")
        if not adaptive_enabled:
            hidden.add("lcm_retrieve")
        expected = [schema for schema in original if schema["name"] not in hidden]
        expected_bytes = json.dumps(expected).encode("utf-8")
        assert json.dumps(registered).encode("utf-8") == expected_bytes
        assert json.dumps(ctx.engine.get_tool_schemas()).encode("utf-8") == expected_bytes
        for name in hidden:
            assert name not in module.get_recall_policy()
    finally:
        ctx.engine.shutdown()
