"""Low-cardinality Prometheus metrics. Monitoring is optional and must never break a run."""
from __future__ import annotations

import os
import logging
from threading import Lock

log = logging.getLogger(__name__)
_lock = Lock()
_started = False
_available = False

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server

    NODE_RUNS = Counter("pipemind_node_runs_total", "PipeMind graph node executions", ["node", "status"])
    NODE_DURATION = Histogram(
        "pipemind_node_duration_seconds", "PipeMind graph node duration",
        ["node"], buckets=(0.01, 0.05, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600),
    )
    NODE_RETRIES = Counter("pipemind_node_retries_total", "Safe local retries performed", ["node"])
    WORKFLOW_RUNS = Counter("pipemind_workflow_runs_total", "PipeMind workflow invocations", ["status"])
    WORKFLOW_DURATION = Histogram(
        "pipemind_workflow_invocation_duration_seconds", "PipeMind graph invocation duration",
        buckets=(0.01, 0.1, 1, 5, 15, 30, 60, 120, 300, 600, 1800),
    )
    ACTIVE_WORKFLOWS = Gauge("pipemind_active_workflows", "Currently executing workflow invocations")
    _available = True
except Exception as exc:  # pragma: no cover - exercised when optional dependency is absent
    log.info("Prometheus metrics disabled: %s", exc)


def record_node(node: str, status: str, duration_s: float, retries: int = 0) -> None:
    if not _available:
        return
    try:
        NODE_RUNS.labels(node=node, status=status).inc()
        NODE_DURATION.labels(node=node).observe(max(0.0, duration_s))
        if retries:
            NODE_RETRIES.labels(node=node).inc(retries)
    except Exception:
        log.debug("Could not record Prometheus node metrics", exc_info=True)


def workflow_started() -> None:
    if _available:
        try:
            ACTIVE_WORKFLOWS.inc()
        except Exception:
            pass


def workflow_finished(status: str, duration_s: float | None = None) -> None:
    if _available:
        try:
            ACTIVE_WORKFLOWS.dec()
            WORKFLOW_RUNS.labels(status=status if status in {"completed", "failed", "rejected", "running"} else "other").inc()
            if duration_s is not None:
                WORKFLOW_DURATION.observe(max(0.0, duration_s))
        except Exception:
            pass


def start_metrics_server() -> bool:
    """Start the scrape endpoint once per process; disabled unless explicitly enabled."""
    global _started
    if not _available or os.getenv("PROMETHEUS_METRICS_ENABLED", "1").strip().lower() in {"0", "false", "no"}:
        return False
    with _lock:
        if _started:
            return True
        try:
            host = os.getenv("PROMETHEUS_METRICS_HOST", "0.0.0.0")
            port = int(os.getenv("PROMETHEUS_METRICS_PORT", "8000"))
            start_http_server(port, addr=host)
            _started = True
            log.info("Prometheus metrics endpoint listening on %s:%s", host, port)
            return True
        except Exception as exc:
            # Monitoring must not prevent the ML workflow from starting.
            log.warning("Prometheus endpoint could not start; continuing without metrics: %s", exc)
            return False
