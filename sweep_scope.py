"""Deadline- and stop-aware scope for threshold-sweep summary calls.

A threshold full sweep owns a wall-clock budget. :func:`sweep_call_scope`
runs an auxiliary summary call under Hermes interrupt protection whose
explicit-cancel check also fires once the sweep deadline passes (or a caller
``stop_check`` turns true), so a call the sweep can no longer use is stopped
through Hermes' explicit-cancel path: never a provider failure, no fallback
route, no unhealthy mark. On hosts without ``cancel_check`` support the live
stream deadline is capped at the sweep deadline instead.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import time
from typing import Any, Callable, Iterator, Optional

from .escalation import SummaryDeadlineExhausted

logger = logging.getLogger(__name__)


def _aux_module() -> Any:
    try:
        return importlib.import_module("agent.auxiliary_client")
    except Exception:
        return None


def _host_cancel_source(aux: Any) -> Callable[[], bool]:
    """This thread's explicit-cancel source (host Event or check), read live."""
    protection = getattr(aux, "_aux_interrupt_protection", None)
    host_is_set = getattr(getattr(protection, "cancel_event", None), "is_set", None)
    host_check = getattr(protection, "cancel_check", None)

    def cancelled() -> bool:
        for source in (host_is_set, host_check):
            if callable(source):
                try:
                    if source():
                        return True
                except Exception:
                    logger.debug("host aux cancel check failed", exc_info=True)
        return False

    return cancelled


def _enter(stack: contextlib.ExitStack, factory: Callable[[], Any]) -> bool:
    try:
        stack.enter_context(factory())
        return True
    except Exception:
        logger.debug("LCM sweep could not install a host aux hook", exc_info=True)
        return False


@contextlib.contextmanager
def sweep_stream_deadline(deadline: Optional[float]) -> Iterator[None]:
    """Cap the host's live stream deadline at the sweep's own ``deadline``.

    Fallback for hosts whose interrupt protection predates ``cancel_check``:
    with a progress hook installed, Hermes treats a call's ``timeout`` as an
    inter-chunk idle timeout, so a steadily streaming summary would otherwise
    run on to the host's (much later) compression deadline.
    """
    install = None
    host = None
    if deadline is not None:
        aux = _aux_module()
        install = getattr(aux, "aux_stream_deadline", None)
        host = getattr(getattr(aux, "_aux_stream_deadline", None), "value", None)
    if not callable(install):
        yield
        return

    def clamped() -> float:
        try:
            current = host() if callable(host) else host
        except Exception:
            current = None
        if isinstance(current, (int, float)):
            return min(float(current), float(deadline))
        return float(deadline)

    with install(clamped):
        yield


@contextlib.contextmanager
def sweep_call_scope(
    deadline: Optional[float],
    stop_check: Optional[Callable[[], bool]] = None,
) -> Iterator[None]:
    """Run auxiliary calls so the sweep can stop them without a provider failure.

    Installs Hermes interrupt protection whose explicit-cancel check fires on
    the host's own cancel source, on ``stop_check()`` or once ``deadline``
    passes. Hermes unwinds an explicitly cancelled call at once and as a
    ``BaseException``: no fallback route is tried, no route is marked
    unhealthy, no LCM circuit-breaker failure is recorded. A cancel caused by
    the sweep (deadline or stop) leaves this scope as
    :class:`~hermes_lcm.escalation.SummaryDeadlineExhausted`; a host cancel is
    re-raised unchanged. On hosts without ``cancel_check`` support the live
    stream deadline is capped at ``deadline`` instead.
    """
    aux = _aux_module() if deadline is not None or stop_check is not None else None
    if aux is None:
        yield
        return
    host_cancelled = _host_cancel_source(aux)

    def sweep_stopped() -> bool:
        if stop_check is not None:
            try:
                if stop_check():
                    return True
            except Exception:
                logger.debug("LCM sweep stop check failed", exc_info=True)
        return deadline is not None and time.monotonic() >= deadline

    def cancel_requested() -> bool:
        return host_cancelled() or sweep_stopped()

    cancellation = getattr(aux, "AuxiliaryExplicitCancellation", None)
    with contextlib.ExitStack() as stack:
        protection = getattr(aux, "_aux_interrupt_protection", None)
        protect = getattr(aux, "aux_interrupt_protection", None)
        check_installed = False
        if callable(protect):
            try:
                stack.enter_context(protect(True, cancel_check=cancel_requested))
                check_installed = True
            except TypeError:  # host predates cancel_check
                _enter(stack, lambda: protect(True))
            except Exception:
                logger.debug("LCM sweep could not install interrupt protection", exc_info=True)
        outer_event = getattr(protection, "cancel_event", None)
        if check_installed and protection is not None and outer_event is not None:
            # Hermes prefers an inherited cancel_event over cancel_check, so an
            # outer Event would hide the composed check. Its is_set is already
            # part of host_cancelled(); park it while the check is installed.
            protection.cancel_event = None
            stack.callback(setattr, protection, "cancel_event", outer_event)
        if deadline is not None:
            # Belt and braces: Hermes checks the explicit cancel before the
            # stream deadline, so with cancel_check support the cancel wins at
            # the deadline; on older hosts this clamp is the only stop.
            _enter(stack, lambda: sweep_stream_deadline(deadline))
        try:
            yield
        except BaseException as exc:
            if (
                isinstance(cancellation, type)
                and isinstance(exc, cancellation)
                and not host_cancelled()
                and sweep_stopped()
            ):
                raise SummaryDeadlineExhausted(
                    "summary call stopped at the sweep deadline"
                ) from exc
            raise
