"""Run matched Assignment 2 configurations, append one CSV row per task, and report.

Each task prints its tool calls, any content-reuse folds, the verifier's verdict and
its cost as it runs. When the run ends (or with --summary), experiment_report.py
prints the tables and writes summary.md and the figures next to the CSV.
"""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

if __package__ in (None, ""):
    # Run as a file, Python puts this folder first on the path. Put the repository
    # root there instead, so the package imports below resolve the same way as -m.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from assignment2.content import ContentReuse  # noqa: E402
from assignment2.datasets.common import norm_code  # noqa: E402
from assignment2.experiment_report import report  # noqa: E402
from assignment2.policy import TaskMetrics, TaskReusePolicy, measure_task  # noqa: E402

DATASETS = Path(__file__).resolve().parent / "datasets"
DEFAULT_DATASETS = ("tickets", "bugs", "docs", "citations", "hosts", "configs", "revisions", "logs")
MODES = {"baseline": (False, False), "task": (True, False),
         "content": (False, True), "combined": (True, True)}
MODEL = "gemini-3.5-flash-lite"
BUDGET_TOKENS = 600_000
PROMPT = "Read INSTRUCTIONS.md and solve the request in task.json. Write answer.json."
CSV_FIELDS = (
    "run_id", "started_at_utc", "label", "dataset", "mode", "seq", "planned_tasks",
    "planned_per_mode", "model", "max_turns", "budget_tokens", "task_threshold",
    "content_threshold", "content_min_savings",
    "content_min_chars", "index_build_seconds",
) + tuple(field.name for field in fields(TaskMetrics))


def stage_task(env, source, task, workdir):
    for name in ("INSTRUCTIONS.md", "history.jsonl", "db.json"):
        if (env / name).is_file():
            shutil.copy2(env / name, workdir / name)
    shutil.copy2(source, workdir / "task.json")
    if "scenario" in task:
        scenario_id = norm_code(task["scenario"])
        scenario = next(
            (directory for directory in (env / "scenarios").iterdir()
             if directory.is_dir() and norm_code(directory.name) == scenario_id),
            None,
        )
        if scenario is None:
            raise ValueError(f"No scenario directory for {task['scenario']!r}")
        shutil.copytree(scenario, workdir, dirs_exist_ok=True)


def verify_answer(dataset, task_id, answer):
    result = subprocess.run(
        [sys.executable, "-B", str(dataset / "verify.py"), "--tid", task_id, "--answer", str(answer)],
        capture_output=True, text=True,
    )
    output = result.stdout.splitlines()
    if result.returncode == 0 and f"PASS {task_id}" in output:
        return True
    if result.returncode == 1 and f"FAIL {task_id}" in output:
        return False
    raise RuntimeError(f"Verifier error for {task_id}: {result.stderr.strip() or result.stdout.strip()}")


def approve_answer_write(call, _reason):
    # The stock bash tool can reach outside the workdir, including verifier inputs.
    if call["name"] not in {"write_file", "edit_file"}:
        return False
    path = call.get("args", {}).get("path")
    return isinstance(path, str) and Path(path) == Path("answer.json")


# ---------------------------------------------------------------- terminal output

def short(value, limit=60):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe_task(task):
    if "kind" in task:
        return " · ".join(str(task[key]) for key in ("scenario", "kind", "target") if task.get(key))
    for key in ("subject", "title"):
        if task.get(key):
            return short(task[key], 70)
    return short((task.get("citation") or {}).get("title", ""), 70)


def describe_call(call):
    arguments = call.get("args") or {}
    parts = []
    for key, value in arguments.items():
        if key == "content":
            parts.append(f"content=<{len(str(value)):,} chars>")
        else:
            parts.append(f"{key}={short(value, 50)}")
    return " ".join(parts[:3])


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


class Console:
    """Live progress: one header per task, its tool calls, and a verdict line."""

    def __init__(self, total, quiet):
        self.total, self.quiet = total, quiet
        self.done = 0
        self.started = perf_counter()
        self.folds = []

    def task_header(self, dataset, mode, task):
        self.folds = []
        elapsed = perf_counter() - self.started
        eta = f" · ETA {duration(elapsed / self.done * (self.total - self.done))}" if self.done else ""
        print(f"\n[{self.done + 1:>4}/{self.total} · {duration(elapsed)} elapsed{eta}] "
              f"{dataset}/{mode} · seq {task['seq']} · {task['tid']} · {describe_task(task)}",
              flush=True)

    def event(self, kind, payload):
        if kind != "tool_end" or self.quiet:
            return
        call, result = payload["call"], str(payload["result"])
        if result.startswith(("BLOCKED", "ERROR")):
            outcome = short(result, 70)
        else:
            outcome = f"{len(result):,} chars"
        print(f"      · {call['name']} {describe_call(call)} → {outcome}", flush=True)

    def watch_content(self, content):
        """Log each fold. This wraps the layer's internal step for display only."""
        abbreviate = content._abbreviate

        def logged(result_id, label, text):
            shown = abbreviate(result_id, label, text)
            if shown != text:
                self.folds.append(len(text) - len(shown))
                if not self.quiet:
                    kind = "identical" if shown.startswith("[reuse] Identical") else "diff"
                    print(f"      ↺ content reuse ({kind}): tool result #{result_id} "
                          f"{len(text):,} → {len(shown):,} chars", flush=True)
            return shown

        content._abbreviate = logged

    def task_result(self, metrics, answer):
        self.done += 1
        mark = "✓ PASS" if metrics.verified else "✗ FAIL"
        overhead = 1000 * (metrics.task_reuse_seconds + metrics.content_reuse_seconds)
        if metrics.reused:
            how = "reused a verified answer (agent skipped)"
        else:
            tokens = "unknown" if metrics.input_tokens is None else f"{metrics.input_tokens:,}"
            how = (f"agent · {metrics.tool_calls} tool calls · {metrics.model_requests} model requests"
                   f" · {tokens} input tokens")
        folds = (f" · {len(self.folds)} fold(s) saved {sum(self.folds):,} chars"
                 if self.folds else "")
        print(f"   {mark} · {how} · {metrics.elapsed_seconds:.1f} s"
              f" · reuse overhead {overhead:.1f} ms{folds}", flush=True)
        print(f"     answer: {short(answer, 110)}", flush=True)


def mode_summary(dataset, mode, results):
    passed = sum(m.verified for m in results)
    reused = sum(m.reused for m in results)
    tokens = sum(m.input_tokens or 0 for m in results)
    seconds = sum(m.elapsed_seconds for m in results)
    print(f"\n── {dataset}/{mode} done: {passed}/{len(results)} passed · {reused} reused · "
          f"{sum(m.tool_calls for m in results)} tool calls · {tokens:,} input tokens · "
          f"{seconds:.1f} s", flush=True)


# ---------------------------------------------------------------- the run

def run(args, plan):
    from spartacus.security import Policy

    if not args.offline_reuse:
        from spartacus.provider import api_key
        api_key("gemini")

    run_id = uuid4().hex[:12]
    label = args.label or "main"
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    planned_per_mode = sum(len(tasks) for _, tasks in plan)
    console = Console(planned_per_mode * len(args.modes), args.quiet)
    permission_policy = Policy("safe", approver=approve_answer_write)
    print(f"\nRun {run_id} · label {label} · model {MODEL} · max {args.max_turns} turns · "
          f"budget {BUDGET_TOKENS:,} tokens\nThresholds: task {args.task_threshold} · content "
          f"{args.content_threshold} (min 256 chars, 20% savings)\nCSV: {args.csv}", flush=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("a+", newline="", encoding="utf-8") as destination:
        destination.seek(0)
        header = next(csv.reader(destination), None)
        if header is not None and header != list(CSV_FIELDS):
            raise ValueError(f"Unexpected CSV columns in {args.csv}")
        destination.seek(0, 2)
        writer = csv.DictWriter(destination, fieldnames=CSV_FIELDS)
        if header is None:
            writer.writeheader()
            destination.flush()
        for dataset, tasks in plan:
            env = DATASETS / dataset / "env"
            for mode in args.modes:
                use_task, use_content = MODES[mode]
                build_seconds = 0.0
                policy = None
                settings = []
                if use_task:
                    start = perf_counter()
                    policy = TaskReusePolicy(dataset, min_similarity=args.task_threshold)
                    build_seconds = perf_counter() - start
                    settings.append(f"task threshold {args.task_threshold}, history index "
                                    f"built in {build_seconds * 1000:.0f} ms")
                if use_content:
                    settings.append(f"content threshold {args.content_threshold}")
                print(f"\n━━ {dataset} · {mode} · {len(tasks)} tasks"
                      f"{' · ' + '; '.join(settings) if settings else ''} ━━", flush=True)

                results = []
                for source, task in tasks:
                    if args.offline_reuse and policy.lookup(task) is None:
                        raise RuntimeError(f"{task['tid']} needs the agent. Offline reuse stopped.")
                    console.task_header(dataset, mode, task)
                    content = None
                    if use_content:
                        content = ContentReuse(min_similarity=args.content_threshold)
                        console.watch_content(content)
                    with TemporaryDirectory(prefix="assignment2-") as temporary:
                        workdir = Path(temporary)
                        stage_task(env, source, task, workdir)
                        metrics = measure_task(
                            task, workdir, PROMPT,
                            verify_answer=lambda tid, answer: verify_answer(DATASETS / dataset, tid, answer),
                            task_policy=policy, content_reuse=content,
                            model=MODEL, max_turns=args.max_turns, budget_tokens=BUDGET_TOKENS,
                            policy=permission_policy, on_event=console.event,
                            persist=False, enable_subagents=False,
                        )
                        answer_path = workdir / "answer.json"
                        answer = (answer_path.read_text(encoding="utf-8", errors="replace")
                                  if answer_path.is_file() else "(no answer.json written)")
                    writer.writerow({
                        "run_id": run_id, "started_at_utc": started, "label": label,
                        "dataset": dataset, "mode": mode, "seq": task["seq"], "planned_tasks": len(tasks),
                        "planned_per_mode": planned_per_mode, "model": MODEL,
                        "max_turns": args.max_turns, "budget_tokens": BUDGET_TOKENS,
                        "task_threshold": args.task_threshold if use_task else None,
                        "content_threshold": args.content_threshold if use_content else None,
                        "content_min_savings": 0.20 if use_content else None,
                        "content_min_chars": 256 if use_content else None,
                        "index_build_seconds": build_seconds, **asdict(metrics),
                    })
                    destination.flush()
                    build_seconds = 0.0
                    console.task_result(metrics, answer)
                    results.append(metrics)
                mode_summary(dataset, mode, results)
    print(f"\nFinished {console.done} task runs in {duration(perf_counter() - console.started)}.",
          flush=True)
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("experiment_results.csv"))
    parser.add_argument("--label", help="Label the run, or pick the rows to report (default: newest)")
    parser.add_argument("--out", type=Path, help="Folder for summary.md and figures "
                        "(default: results_<label> next to the CSV)")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                        choices=(*DEFAULT_DATASETS, "code", "threads"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=tuple(MODES))
    parser.add_argument("--limit", type=int, help="Take the first N tasks per dataset by sequence")
    parser.add_argument("--task-id", help="Run a specific task in the selected dataset")
    parser.add_argument("--task-threshold", type=float, default=0.55)
    parser.add_argument("--content-threshold", type=float, default=0.70)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--quiet", action="store_true",
                        help="Print one line per task instead of every tool call")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip the tables and figures at the end of a run")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--plan", action="store_true", help="Print the task counts without running them")
    actions.add_argument("--summary", action="store_true",
                         help="Print the tables and write summary.md and figures from the CSV")
    actions.add_argument("--offline-reuse", action="store_true", help="Run only pre-existing task reuse hits")
    args = parser.parse_args()
    if args.summary:
        report(args.csv, args.label, args.out)
        return
    if (args.limit is not None and args.limit < 1) or args.max_turns < 1:
        parser.error("--limit and --max-turns must be positive")
    if not all(0 <= value <= 1 for value in (args.task_threshold, args.content_threshold)):
        parser.error("Thresholds must be between 0 and 1")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.modes)) != len(args.modes):
        parser.error("List each dataset and mode once")
    if args.offline_reuse and tuple(args.modes) != ("task",):
        parser.error("--offline-reuse requires --modes task")

    plan = []
    for dataset in args.datasets:
        incoming = DATASETS / dataset / "env" / "incoming"
        tasks = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in incoming.glob("*.json")
                 if args.task_id is None or path.stem == args.task_id]
        tasks.sort(key=lambda item: (item[1]["seq"], item[1]["tid"]))
        if tasks:
            plan.append((dataset, tasks[:args.limit]))
    if not plan:
        parser.error("No tasks match the selection")
    for dataset, tasks in plan:
        print(f"{dataset}: {len(tasks)} tasks in each of {len(args.modes)} modes")
    print(f"Total: {sum(len(tasks) for _, tasks in plan) * len(args.modes)} task runs", flush=True)
    if args.plan:
        return
    label = args.label or "main"
    try:
        run(args, plan)
    except KeyboardInterrupt:
        print("\nStopped. Every finished task is already saved in the CSV.", flush=True)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Experiment stopped: {error}\n")
    if not args.no_report:
        report(args.csv, label, args.out)


if __name__ == "__main__":
    main()
