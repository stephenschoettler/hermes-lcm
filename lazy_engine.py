"""Lazy LCMEngine binding: loading the plugin must not open storage.

Cron external workers (``-m cron.scheduler --external-worker-file``) and other
short-lived entry points load every installed plugin — hermes-lcm included —
for secret and tool discovery. Eagerly constructing ``LCMEngine`` there opens
the owning profile's ``lcm.db``, and the worker's interpreter exit performs a
WAL last-close checkpoint+unlink while the live gateway's idle connections
still hold the generation (WAL churn: gateway wal/shm fds go deleted every
cron tick).

The proxy defers ``LCMEngine`` construction until the first attribute access —
i.e. until this process actually uses an LCM capability (context-engine call,
tool dispatch, /lcm command, ingest hook). It must stay a real
``ContextEngine`` subclass (the host contract-checks inheritance) and forward
*everything* through ``__getattribute__``: the contract's token-state class
attributes are read directly by the host, so a plain ``__getattr__`` proxy
would answer them with base-class defaults instead of the engine's.
"""

from __future__ import annotations

import threading

from agent.context_engine import ContextEngine

# Resolved on the proxy itself; everything else forwards to the bound engine.
# ``__class__`` must stay local: ABC ``isinstance`` probes it during
# register_context_engine. ``name`` too: the host logs/keys the registered
# engine by ``engine.name`` at registration time in every process, and that
# is static metadata, not storage state (LCMEngine.name is always "lcm").
_PROXY_OWN_ATTRS = frozenset(
    {"_factory_args", "_engine", "_lock", "bind", "bound", "name", "__class__"}
)


class LazyLCMEngine(ContextEngine):
    """Thread-safe once-bound transparent proxy for LCMEngine."""

    name = "lcm"  # static contract identity; see _PROXY_OWN_ATTRS

    def __init__(self, *, config, hermes_home: str):
        self._factory_args = (config, hermes_home)
        self._engine = None
        self._lock = threading.Lock()

    def bind(self):
        """Construct the real engine on first use; safe under concurrent turns."""
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    from .engine import LCMEngine

                    config, hermes_home = self._factory_args
                    self._engine = LCMEngine(config=config, hermes_home=hermes_home)
        return self._engine

    @property
    def bound(self) -> bool:
        return self._engine is not None

    def __getattribute__(self, name):
        if name in _PROXY_OWN_ATTRS:
            return object.__getattribute__(self, name)
        return getattr(object.__getattribute__(self, "bind")(), name)


# All contract members forward through __getattribute__; the ABC stubs are
# unreachable, so instantiation must not demand overrides.
LazyLCMEngine.__abstractmethods__ = frozenset()
