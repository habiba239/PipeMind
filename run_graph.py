from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from langgraph.checkpoint.sqlite import SqliteSaver

from agents.assessment.agent import AssessmentAgent
from agents.critic.agent import CriticAgent
from agents.planning.agent import PlanningAgent
from agents.reporting.pdf_report_service import PDFReportService
from agents.reporting.report_agent import ReportingAgent
from agents.reporting.report_generator import ReportGenerator
from agents.reporting.pdf_agent import make_llm_call
from config.settings import settings
from core.graph.deps import GraphDeps
from core.graph.main_graph import PipeMindRun, build_main_graph
from services.execution.factory import create_execution_agent, create_optimization_planner
from services.llm.factory import create_chat_model
from services.registry.registry_service import RegistryService
from services.tracking.tracing import Tracer
from services.tracking.tracking_service import ExperimentTracking


def load_catalogs() -> dict:
    names = ("models", "preprocessing", "metrics", "splits", "optimization")
    return {n: json.loads((ROOT / "catalogs" / f"{n}.json").read_text(encoding="utf-8")) for n in names}


def ask(payload: dict):
    kind = payload["kind"]
    if kind == "clarification":
        print(f"\n[{payload['stage']}] PipeMind needs clarification:")
        return [input(f"  {q}\n  > ").strip() for q in payload["questions"]]
    if kind == "assessment_approval":
        print("\n=== ASSESSMENT ===")
        for k in ("objective", "task_type", "target_column", "target_source", "excluded_columns"):
            print(f"{k:16}: {payload.get(k)}")
        if input("Approve objective + task + target together? [y/n]: ").lower().startswith("y"):
            return {"approved": True}
        return {"approved": False, "correction": input("What should be corrected? ").strip()}
    if kind == "optimization_approval":
        print("\n=== OPTIONAL OPTIMIZATION ===")
        print(f"Eligible models: {payload['eligible_models']}  (max {payload['max_trainings']} extra trainings in total)")
        for m, ev in payload["evidence"].items():
            print(f"  {m}: {ev}")
        return {"approved": input("Run one bounded optimization round? [y/n]: ").lower().startswith("y")}
    if kind == "final_approval":
        f = payload["final_result"]
        test_value = f.get("best_test_metric_value")
        print(f"\n=== FINAL RESULT ({f['source']}) ===\nBest: {f['best_model_name']}  {f['primary_metric']}: "
              f"validation={f['best_metric_value']:.4f}" + (f"  test={test_value:.4f}" if test_value is not None else "")
              + f"  critic={payload['critic_verdict']}")
        if payload.get("critic_warning"):
            print(f"\n!!! WARNING: {payload['critic_warning']}\n")
        return {"approved": input("Approve and generate the report? [y/n]: ").lower().startswith("y")}
    raise ValueError(f"Unknown interrupt: {kind}")


def _max_tokens(agent: str, default: int) -> int:
    """Output-token budget per agent; override with <AGENT>_LLM_MAX_TOKENS (e.g. PLANNING_LLM_MAX_TOKENS=32000).
    Reasoning models spend part of this budget on hidden thinking, so they may need more than the default."""
    raw = os.getenv(f"{agent}_LLM_MAX_TOKENS", "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{agent}_LLM_MAX_TOKENS must be an integer.") from exc
    if value < 1000:
        raise ValueError(f"{agent}_LLM_MAX_TOKENS must be at least 1000.")
    return value


def format_failure(state: dict, thread: str, csv: str = "<csv>", objective: str = "<objective>") -> str:
    """Readable failure summary: what failed, why, and how to continue (completed work is kept)."""
    from core.contracts.workflow_error import recovery_hint
    from core.graph.nodes import retry_target
    err = state.get("workflow_error") or {}
    lines = ["", "Run failed.",
             f"  Failed step : {err.get('source_node') or state.get('failed_node') or 'unknown'}",
             f"  Error       : {err.get('error_code', 'UNKNOWN')} - {str(err.get('message', ''))[:300]}",
             f"  What to do  : {recovery_hint(err)}"]
    if retry_target(state):
        lines.append(f"  Then resume : python run_graph.py {csv} \"{objective}\" --thread {thread}   "
                     f"(continues from '{retry_target(state)}'; completed steps are NOT redone)")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("objective"); ap.add_argument("--thread")
    ap.add_argument("--no-retry", action="store_true", help="when resuming a failed thread, only show its status")
    args = ap.parse_args()
    from services.monitoring.metrics import start_metrics_server
    start_metrics_server()
    experiment_id = f"exp-{uuid.uuid4().hex[:8]}"
    thread = args.thread or experiment_id
    run_id = f"run-{uuid.uuid4().hex[:8]}"
    out = Path(settings.output_dir); out.mkdir(parents=True, exist_ok=True)
    tracer = Tracer(experiment_id=experiment_id, run_id=run_id, session_id=thread)
    catalogs = load_catalogs()
    if settings.e2b.api_key and os.getenv("SANDBOX_PREFLIGHT", "1").strip() != "0":
        from services.execution.sandbox_preflight import run_preflight
        from services.execution.sandbox_session import E2BSandboxSession
        report = run_preflight(E2BSandboxSession(api_key=settings.e2b.api_key, template_id=settings.e2b.template_id),
                               template_id=settings.e2b.template_id)
        print(report.render())
        if report.fatal:
            print("\nStopping before the run starts. Fix the sandbox template (docs/E2B_TEMPLATE.md) or set SANDBOX_PREFLIGHT=0 to skip this check.")
            return 2
    pdf_llm_call = None
    reporting_llm_error = None
    if settings.reporting_llm.provider and settings.reporting_llm.model:
        try:
            pdf_llm_call = make_llm_call(create_chat_model(settings.reporting_llm, max_tokens=_max_tokens("REPORTING", 8192)))
        except Exception as exc:
            # A Reporting LLM failure must not prevent the deterministic PDF fallback.
            reporting_llm_error = f'{type(exc).__name__}: {exc}'
    else:
        missing = []
        if not settings.reporting_llm.provider:
            missing.append('REPORTING_LLM_PROVIDER')
        if not settings.reporting_llm.model:
            missing.append('REPORTING_LLM_MODEL')
        reporting_llm_error = 'Missing .env setting(s): ' + ', '.join(missing)
    deps = GraphDeps(
        assessment=AssessmentAgent(llm=create_chat_model(settings.assessment_llm, max_tokens=_max_tokens("ASSESSMENT", 16000))),
        planning=(lambda llm: PlanningAgent(phase1_llm=llm, phase2_llm=llm))(create_chat_model(settings.planning_llm, max_tokens=_max_tokens("PLANNING", 16000))),
        execution=create_execution_agent(settings, tracer=tracer, output_dir=out),
        critic=CriticAgent(llm=create_chat_model(settings.critic_llm, max_tokens=_max_tokens("CRITIC", 12000)), metrics_catalog=catalogs["metrics"],
                           optimization_catalog=catalogs["optimization"], model_catalog=catalogs["models"],
                           preprocessing_catalog=catalogs["preprocessing"]),
        optimization_planner=create_optimization_planner(settings, tracer=tracer), catalogs=catalogs, output_dir=out,
        tracking=ExperimentTracking(settings.tracking_dir), registry=RegistryService(out),
        reporting=ReportingAgent(ReportGenerator(), PDFReportService(llm_call=pdf_llm_call, llm_unavailable_reason=reporting_llm_error), output_dir=out / "reports"), tracer=tracer, max_revisions=settings.max_revisions,
        optimization_max_trainings=settings.optimization_max_trainings, random_state=settings.random_state)
    conn = sqlite3.connect(out / "checkpoints.sqlite", check_same_thread=False)
    saver = SqliteSaver(conn)
    try:
        run = PipeMindRun(build_main_graph(deps, saver), thread, tracer=tracer)
        existing_state = run.state()
        if existing_state:
            print(f"Resuming thread {thread}")
            # Reuse the persisted IDs, not the newly generated placeholders, so
            # every resume attaches to the same experiment trace and tracking run.
            tracer.experiment_id = existing_state.get("experiment_id", experiment_id)
            tracer.run_id = existing_state.get("run_id", run_id)
            tracer.session_id = existing_state.get("session_id", thread)
            if existing_state.get("status") == "failed" and not args.no_retry and run.can_retry():
                print(f"Previous run failed at '{existing_state.get('failed_node') or (existing_state.get('workflow_error') or {}).get('source_node')}'"
                      f" - retrying that step; completed steps are kept.")
                run.retry_failed()
        else:
            run.start(run_id=run_id, session_id=thread, experiment_id=experiment_id,
                      csv_path=str(Path(args.csv).resolve()), objective=args.objective)
        while (payload := run.pending()) is not None:
            run.resume(ask(payload))
        st = run.state()
    finally:
        conn.close()
    tracer.flush()
    print(f"\nStatus: {st.get('status')}  (thread {thread})")
    for e in st.get("errors", []):
        print("ERROR:", e)
    if st.get("status") == "failed":
        print(format_failure(st, thread, args.csv, args.objective))
    return 0 if st.get("status") in {"completed", "rejected"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
