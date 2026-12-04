"""Tables and plots for the Assignment 2 experiments, built from the runner's CSV.

Every task keeps its latest row per configuration. Comparisons use only the tasks
that every configuration of a dataset has finished, so a run that is still going,
or one that was stopped, still compares like with like.
"""

import csv
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

DATASETS = Path(__file__).resolve().parent / "datasets"
RUNNER = "python3 -B Assignment2_COMP_580/assignment2/run_experiments.py"
DATASET_ORDER = ("tickets", "bugs", "docs", "citations", "hosts", "configs",
                 "code", "threads", "revisions", "logs")
MODES = ("baseline", "task", "content", "combined")
# Categorical slots 1-4 of the reference palette, one per mode, in fixed order.
COLORS = {"baseline": "#257de0", "task": "#f47230", "content": "#00b894", "combined": "#f2a600"}
MARKERS = {"baseline": "o", "task": "s", "content": "^", "combined": "D"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
METRICS = ("tasks", "passed", "reused", "reused_passed", "tool_calls", "model_requests",
           "input_tokens", "tokens_missing", "time", "overhead")


class Config(NamedTuple):
    mode: str
    task_threshold: str
    content_threshold: str

    @property
    def thresholds(self):
        return "/".join(value for value in (self.task_threshold, self.content_threshold) if value)

    def sort_key(self):
        return MODES.index(self.mode), self.task_threshold, self.content_threshold


# ---------------------------------------------------------------- data

def latest_label(path):
    """The label of the newest row that is not the offline smoke test."""
    label = None
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["label"] != "offline-smoke":
                label = row["label"]
    return label


def load(path, label):
    """Return {dataset: {config: {task_id: row}}} with the latest row per task."""
    groups = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["label"] == label:
                config = Config(row["mode"], row["task_threshold"], row["content_threshold"])
                groups[row["dataset"]][config][row["task_id"]] = row
    order = {name: index for index, name in enumerate(DATASET_ORDER)}
    return {dataset: dict(groups[dataset]) for dataset in sorted(groups, key=order.get)}


def pair(groups):
    """Keep the tasks every configuration of a dataset finished; count the rest."""
    paired, dropped = {}, {}
    for dataset, configs in groups.items():
        common = set.intersection(*(set(rows) for rows in configs.values()))
        paired[dataset] = {config: [rows[task] for task in sorted(common)]
                           for config, rows in configs.items()}
        dropped[dataset] = sum(len(rows) - len(common) for rows in configs.values())
    return paired, dropped


def stats(rows):
    tokens = [row["input_tokens"] for row in rows]
    build = sum(float(row["index_build_seconds"]) for row in rows)
    return {
        "tasks": len(rows),
        "passed": sum(row["verified"] == "True" for row in rows),
        "reused": sum(row["reused"] == "True" for row in rows),
        "reused_passed": sum(row["reused"] == "True" and row["verified"] == "True" for row in rows),
        "tool_calls": sum(int(row["tool_calls"]) for row in rows),
        "model_requests": sum(int(row["model_requests"]) for row in rows),
        "input_tokens": sum(int(token) for token in tokens if token),
        "tokens_missing": sum(not token for token in tokens),
        "time": build + sum(float(row["elapsed_seconds"]) for row in rows),
        "overhead": build + sum(float(row["task_reuse_seconds"]) + float(row["content_reuse_seconds"])
                                for row in rows),
    }


def combine(parts):
    return {metric: sum(part[metric] for part in parts) for metric in METRICS}


def per_task(value, total):
    return value["tasks"] and value[total] / value["tasks"]


def accuracy(value):
    return value["tasks"] and value["passed"] / value["tasks"]


# ---------------------------------------------------------------- tables

def _int(value):
    return f"{value:,}"


def _tokens(value):
    return f"{value['input_tokens']:,}" + (f" ({value['tokens_missing']} unknown)" if value["tokens_missing"] else "")


def _change(new, old):
    return "—" if not old else f"{(new - old) / old:+.1%}"


def _reused(value):
    return f"{value['reused']} ({value['reused_passed']} pass)" if value["reused"] else "0"


def table(headers, rows, numeric_from=1):
    align = ["---" if index < numeric_from else "---:" for index in range(len(headers))]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def overall_table(overall, names):
    base = overall.get(_baseline(overall))
    rows = []
    for config, value in overall.items():
        relative = base is not None and config.mode != "baseline"
        rows.append((
            names[config], value["tasks"], f"{accuracy(value):.1%}", _reused(value),
            _int(value["tool_calls"]), _int(value["model_requests"]), _tokens(value),
            f"{value['time']:.1f}", f"{value['overhead']:.3f}",
            _change(value["input_tokens"], base["input_tokens"]) if relative else "—",
            _change(value["tool_calls"], base["tool_calls"]) if relative else "—",
            _change(value["model_requests"], base["model_requests"]) if relative else "—",
            _change(value["time"], base["time"]) if relative else "—",
        ))
    return table(("Configuration", "Tasks", "Accuracy", "Reused (verified)", "Tool calls",
                  "Model requests", "Input tokens", "Total time (s)", "MinHash overhead (s)",
                  "Δ input tokens", "Δ tool calls", "Δ model requests", "Δ time"), rows)


def dataset_table(by_dataset, names):
    rows = []
    for dataset, configs in by_dataset.items():
        for config, value in configs.items():
            rows.append((dataset, names[config], value["tasks"], f"{accuracy(value):.1%}",
                         _reused(value), _int(value["tool_calls"]), _int(value["model_requests"]),
                         _tokens(value), f"{value['time']:.1f}", f"{value['overhead']:.3f}"))
    return table(("Dataset", "Configuration", "Tasks", "Accuracy", "Reused (verified)",
                  "Tool calls", "Model requests", "Input tokens", "Total time (s)",
                  "MinHash overhead (s)"), rows, numeric_from=2)


def savings_table(by_dataset, names):
    rows = []
    for dataset, configs in by_dataset.items():
        base = configs.get(_baseline(configs))
        if base is None:
            continue
        for config, value in configs.items():
            if config.mode == "baseline":
                continue
            saved = base["time"] - value["time"]
            ratio = f"{value['overhead'] / saved:.2%}" if saved > 0 else "no time saved"
            rows.append((dataset, names[config],
                         f"{(accuracy(value) - accuracy(base)) * 100:+.1f} pp",
                         _change(value["input_tokens"], base["input_tokens"]),
                         _change(value["tool_calls"], base["tool_calls"]),
                         _change(value["model_requests"], base["model_requests"]),
                         f"{saved:+.1f}", f"{value['overhead']:.3f}", ratio))
    return table(("Dataset", "Configuration", "Δ accuracy", "Δ input tokens", "Δ tool calls",
                  "Δ model requests", "Time saved (s)", "MinHash overhead (s)",
                  "Overhead ÷ time saved"), rows, numeric_from=2)


def _baseline(configs):
    return next((config for config in configs if config.mode == "baseline"), None)


def display_names(configs):
    """Name a config by its mode, adding thresholds only where a mode has several."""
    per_mode = defaultdict(set)
    for config in configs:
        per_mode[config.mode].add(config)
    return {config: config.mode if len(per_mode[config.mode]) == 1 or not config.thresholds
            else f"{config.mode} @ {config.thresholds}" for config in configs}


def primary_configs(configs, groups):
    """One config per mode for the main charts.

    Prefer the thresholds the combined mode ran with (the runner's defaults when
    there is no combined run), then the config with the most rows.
    """
    combined = [c for c in configs if c.mode == "combined"]
    main_task = combined[0].task_threshold if combined else "0.55"
    main_content = combined[0].content_threshold if combined else "0.7"

    def rank(config):
        matches = (config.task_threshold in ("", main_task)) + (config.content_threshold in ("", main_content))
        rows = sum(len(group.get(config, ())) for group in groups.values())
        return matches, rows

    best = {}
    for config in configs:
        if config.mode not in best or rank(config) > rank(best[config.mode]):
            best[config.mode] = config
    return [best[mode] for mode in MODES if mode in best]


def sweeps(configs):
    """Modes run at more than one threshold, with the threshold field that varies."""
    found = {}
    for mode, field in (("task", "task_threshold"), ("content", "content_threshold")):
        values = {getattr(config, field) for config in configs if config.mode == mode}
        if len(values) > 1:
            found[mode] = field
    return found


# ---------------------------------------------------------------- plots

def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160,
    })
    return plt


def _legend(fig, configs, names, marker=False):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], marker=MARKERS[c.mode], color=COLORS[c.mode], linestyle="",
                      markersize=8, label=names[c]) if marker
               else Patch(color=COLORS[c.mode], label=names[c]) for c in configs]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1.0), fontsize=9)


def _bars(ax, groups, configs, value):
    """Grouped bars, one group per x label, with a small gap between bars.

    ``value(group, config)`` gives the bar height for one config in one group.
    """
    width = 0.8 / len(configs)
    for index, config in enumerate(configs):
        xs, ys = [], []
        for position, group in enumerate(groups):
            if config in group:
                xs.append(position + (index - (len(configs) - 1) / 2) * width)
                ys.append(value(group, config))
        ax.bar(xs, ys, width * 0.92, color=COLORS[config.mode])


def plot_overall(plt, overall, configs, names, out):
    panels = (("Accuracy (%)", lambda v: 100 * accuracy(v)),
              ("Input tokens (thousands)", lambda v: v["input_tokens"] / 1000),
              ("Tool calls", lambda v: v["tool_calls"]),
              ("Model requests", lambda v: v["model_requests"]),
              ("Total time incl. overhead (s)", lambda v: v["time"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 3.6))
    for ax, (title, value) in zip(axes, panels):
        for position, config in enumerate(configs):
            bars = ax.bar(position, value(overall[config]), 0.72, color=COLORS[config.mode])
            ax.bar_label(bars, fmt="%.3g", padding=2, fontsize=8, color=TEXT)
        ax.set_title(title)
        ax.set_xticks(range(len(configs)), [names[c] for c in configs], rotation=20)
        ax.margins(y=0.15)
    fig.suptitle("All datasets: totals by configuration", y=1.04, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_datasets(plt, by_dataset, configs, names, out):
    datasets = list(by_dataset)
    groups = [by_dataset[d] for d in datasets]
    panels = (("Accuracy (%)", lambda v: 100 * accuracy(v)),
              ("Input tokens per task (thousands)", lambda v: per_task(v, "input_tokens") / 1000),
              ("Tool calls per task", lambda v: per_task(v, "tool_calls")),
              ("Time per task (s)", lambda v: per_task(v, "time")))
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    for ax, (title, value) in zip(axes.flat, panels):
        _bars(ax, groups, configs, lambda group, config, value=value: value(group[config]))
        ax.set_title(title)
        ax.set_xticks(range(len(datasets)), datasets)
    _legend(fig, configs, names)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_efficiency(plt, by_dataset, overall, configs, names, out):
    panels = [("all datasets", overall)] + [(d, c) for d, c in by_dataset.items()]
    panels = [(name, group) for name, group in panels if _baseline(group) in group]
    if not panels:
        return False
    columns = 3
    rows = -(-len(panels) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(12, 3.4 * rows), squeeze=False)
    for ax, (name, group) in zip(axes.flat, panels):
        base = group[_baseline(group)]
        accuracies = []
        # Each later mode is drawn a little smaller, so identical points stay visible.
        for index, config in enumerate(configs):
            if config not in group or not base["input_tokens"]:
                continue
            value = group[config]
            accuracies.append(100 * accuracy(value))
            ax.scatter(100 * value["input_tokens"] / base["input_tokens"], accuracies[-1],
                       s=150 - 30 * index, marker=MARKERS[config.mode], color=COLORS[config.mode],
                       edgecolors="white", linewidths=1.5, zorder=3 + index)
        ax.axvline(100, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(name + (" (up and left is better)" if name == "all datasets" else ""))
        ax.set_xlabel("Input tokens (% of baseline)")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, axis="both")
        ax.margins(x=0.2)
        if accuracies:
            ax.set_ylim(max(-2, min(accuracies) - 10), min(102, max(accuracies) + 10))
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    _legend(fig, configs, names, marker=True)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.1 / rows))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_overhead(plt, by_dataset, configs, names, out):
    reuse = [c for c in configs if c.mode != "baseline"]
    datasets = [d for d, group in by_dataset.items() if _baseline(group) in group]
    if not reuse or not datasets:
        return False

    def saved(field, scale):
        def value(group, config):
            base = group[_baseline(group)]
            return (per_task(base, field) - per_task(group[config], field)) / scale
        return value

    panels = (("MinHash overhead per task (ms, log scale)",
               lambda g, c: max(1000 * per_task(g[c], "overhead"), 1e-3)),
              ("Time saved per task vs. baseline (s)", saved("time", 1)),
              ("Input tokens saved per task vs. baseline (thousands)", saved("input_tokens", 1000)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (title, value) in zip(axes, panels):
        _bars(ax, [by_dataset[d] for d in datasets], reuse, value)
        ax.set_title(title)
        ax.set_xticks(range(len(datasets)), datasets, rotation=20)
    from matplotlib.ticker import FuncFormatter, NullFormatter
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    for ax in axes[1:]:
        ax.axhline(0, color=MUTED, linewidth=0.8)  # above zero = the reuse mode saved
    _legend(fig, reuse, names)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_thresholds(plt, overall, configs, found, out):
    base = overall.get(_baseline(overall))
    panels = (("Accuracy (%)", lambda v: 100 * accuracy(v)),
              ("Tasks reused (%)", lambda v: 100 * v["reused"] / v["tasks"] if v["tasks"] else 0),
              ("Input tokens per task (thousands)", lambda v: per_task(v, "input_tokens") / 1000))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (title, value) in zip(axes, panels):
        for mode, field in found.items():
            points = sorted((float(getattr(c, field)), value(overall[c]))
                            for c in configs if c.mode == mode and c in overall)
            ax.plot(*zip(*points), color=COLORS[mode], marker=MARKERS[mode], linewidth=2,
                    markersize=8, label=f"{mode} (x = {field.replace('_', ' ')})")
        if base is not None:
            ax.axhline(value(base), color=COLORS["baseline"], linestyle="--", linewidth=1.2,
                       label="baseline")
        ax.set_title(title)
        ax.set_xlabel("Similarity threshold")
        ax.grid(True, axis="both")
    axes[0].legend(fontsize=8)
    fig.suptitle("Impact of the similarity threshold", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- report

def reproduce_command(csv_path, label, groups):
    rows = [row for configs in groups.values() for tasks in configs.values() for row in tasks.values()]
    datasets = list(groups)
    parts = [RUNNER, f"--csv {csv_path}",
             f"--label {label}"]
    if set(datasets) != {"tickets", "bugs", "docs", "citations", "hosts", "configs",
                         "revisions", "logs"}:
        parts.append("--datasets " + " ".join(datasets))
    planned = {int(row["planned_tasks"]) for row in rows}
    full = {len(list((DATASETS / d / "env" / "incoming").glob("*.json"))) for d in datasets}
    if len(planned) == 1 and planned != full and planned.pop() < max(full, default=0):
        parts.append(f"--limit {int(rows[0]['planned_tasks'])}")
    for field, flag, default in (("task_threshold", "--task-threshold", 0.55),
                                 ("content_threshold", "--content-threshold", 0.70)):
        values = {float(row[field]) for row in rows if row[field]}
        if len(values) == 1 and values != {default}:
            parts.append(f"{flag} {values.pop()}")
    return " \\\n  ".join(parts)


def report(csv_path, label=None, out_dir=None):
    """Print the tables, write summary.md and the PNG figures, and return the folder."""
    csv_path = Path(csv_path)
    label = label or latest_label(csv_path)
    groups = load(csv_path, label) if label else {}
    if not groups:
        print(f"No rows labelled {label!r} in {csv_path}")
        return None
    out = Path(out_dir) if out_dir else csv_path.parent / f"results_{label}"
    out.mkdir(parents=True, exist_ok=True)

    paired, dropped = pair(groups)
    by_dataset = {d: {c: stats(rows) for c, rows in sorted(configs.items(), key=lambda i: i[0].sort_key())}
                  for d, configs in paired.items()}
    configs = sorted({c for group in by_dataset.values() for c in group}, key=Config.sort_key)
    names = display_names(configs)
    complete = [d for d, group in by_dataset.items() if set(group) == set(configs)]
    overall = {c: combine([by_dataset[d][c] for d in complete]) for c in configs} if complete else {}
    main = primary_configs(configs, groups)
    found = sweeps(configs)
    runs = sorted({row["run_id"] for configs_ in groups.values() for rows in configs_.values()
                   for row in rows.values()})
    model = next(iter(next(iter(next(iter(groups.values())).values())).values()))["model"]

    notes = [f"Label `{label}` · model `{model}` · run(s) {', '.join(runs)}",
             f"Datasets ({len(by_dataset)}): {', '.join(by_dataset)}",
             f"Configurations: {', '.join(names[c] + (f' (threshold {c.thresholds})' if c.thresholds else '') for c in configs)}",
             "Every comparison uses only tasks that all configurations of a dataset finished. "
             "Total time includes the one-time history index build; MinHash overhead is index build "
             "+ task lookup/indexing + content processing. Δ columns are changes from the baseline "
             "(negative = fewer than the baseline)."]
    if sum(dropped.values()):
        notes.append("Not yet comparable (finished by some configurations only): " + ", ".join(
            f"{d} {n} rows" for d, n in dropped.items() if n))
    missing = [d for d in by_dataset if d not in complete]
    if missing:
        notes.append("Left out of the all-datasets totals because not every configuration has "
                     f"started there yet: {', '.join(missing)}")

    sections = [f"# Experiment results: `{label}`", "", *[f"- {n}" for n in notes], ""]
    printed = []
    if overall:
        sections += ["## All datasets", "", overall_table(overall, names), ""]
        printed.append(("All datasets", overall_table(overall, names)))
    sections += ["## Performance across datasets", "", dataset_table(by_dataset, names), "",
                 "## Savings vs. baseline and overhead", "", savings_table(by_dataset, names), ""]
    printed += [("Per dataset", dataset_table(by_dataset, names)),
                ("Savings vs. baseline", savings_table(by_dataset, names))]
    if found:
        sweep = {c: v for c, v in overall.items() if c.mode in found or c.mode == "baseline"}
        sections += ["## Impact of the similarity threshold", "", overall_table(sweep, names), ""]
    else:
        sections += ["## Impact of the similarity threshold", "",
                     "This label has one threshold per mode. For a sweep, run task-only and "
                     "content-only modes at several thresholds under one new label, then make "
                     "its report:", "", "```sh",
                     *[f"{RUNNER} --csv {csv_path} "
                       f"--label threshold --limit 10 --modes task --task-threshold {t}"
                       for t in (0.45, 0.55, 0.70)],
                     *[f"{RUNNER} --csv {csv_path} "
                       f"--label threshold --limit 10 --modes content --content-threshold {t}"
                       for t in (0.55, 0.70, 0.85)],
                     f"{RUNNER} --csv {csv_path} "
                     "--label threshold --limit 10 --modes baseline",
                     f"{RUNNER} --csv {csv_path} "
                     "--summary --label threshold", "```", ""]

    figures = []
    try:
        plt = _pyplot()
    except ImportError:
        plt = None
        sections += ["_Figures skipped: matplotlib is not installed "
                     "(`python3 -m pip install matplotlib`)._", ""]
    if plt is not None:
        if overall:
            plot_overall(plt, overall, main, names, out / "overall_by_mode.png")
            figures.append(("Totals by configuration", "overall_by_mode.png"))
        plot_datasets(plt, by_dataset, main, names, out / "performance_across_datasets.png")
        figures.append(("Performance across datasets", "performance_across_datasets.png"))
        if plot_efficiency(plt, by_dataset, overall, main, names, out / "efficiency_vs_correctness.png"):
            figures.append(("Efficiency vs. correctness", "efficiency_vs_correctness.png"))
        if plot_overhead(plt, by_dataset, main, names, out / "overhead_vs_savings.png"):
            figures.append(("Computational overhead vs. savings", "overhead_vs_savings.png"))
        if found and overall:
            plot_thresholds(plt, overall, configs, found, out / "threshold_impact.png")
            figures.append(("Impact of the similarity threshold", "threshold_impact.png"))
        sections += ["## Figures", ""] + [f"### {t}\n\n![{t}]({f})\n" for t, f in figures]

    sections += ["## Reproduce", "", "```sh", "export PYTHONPATH=Spartacus",
                 reproduce_command(csv_path, label, groups),
                 f"{RUNNER} --csv {csv_path} "
                 f"--summary --label {label}", "```", ""]
    (out / "summary.md").write_text("\n".join(sections), encoding="utf-8")

    print()
    for note in notes:
        print(f"  {note}")
    for title, text in printed:
        print(f"\n## {title}\n\n{text}")
    print(f"\nWrote {out / 'summary.md'}")
    for _, name in figures:
        print(f"Wrote {out / name}")
    if plt is None:
        print("Figures skipped: matplotlib is not installed (python3 -m pip install matplotlib)")
    return out
