"""Check the E2B sandbox/template before running the pipeline.

    python check_sandbox.py

Exit code: 0 = ok/warnings, 1 = template incompatible (missing libraries / version conflict), 2 = sandbox unreachable.
"""
from __future__ import annotations

import sys

from config.settings import settings
from services.execution.sandbox_preflight import run_preflight
from services.execution.sandbox_session import E2BSandboxSession


def main() -> int:
    if not settings.e2b.api_key:
        print("E2B_API_KEY is missing from the environment (.env).")
        return 2
    report = run_preflight(E2BSandboxSession(api_key=settings.e2b.api_key, template_id=settings.e2b.template_id),
                           template_id=settings.e2b.template_id)
    print(report.render())
    return {"ok": 0, "warning": 0, "incompatible": 1}.get(report.status, 2)


if __name__ == "__main__":
    sys.exit(main())
