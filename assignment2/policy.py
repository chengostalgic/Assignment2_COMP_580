"""Reuse verified task answers after checking dataset-specific identity fields."""

import json
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock, get_ident
from time import perf_counter
from typing import Any, NamedTuple

from .content import ContentReuse
from .datasets import common
from .minhash import LSHIndex, text_signature

Record = dict[str, Any]
_MEASUREMENT_LOCK = RLock()

_CORPUS_DATASETS = {"hosts", "configs", "code", "threads", "revisions", "logs"}
_TEXT_FIELDS = {
    "bugs": ("title", "body", "stacktrace"),
    "docs": ("title", "body"),
    "citations": ("raw",),
}
_ANSWER_FIELDS = {
    "tickets": ("resolution_id",),
    "bugs": ("component", "root_cause"),
}
_DOC_ID = re.compile(r"\b(?:CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.I)
_DOC_STATUS = {
    "CHG": {
        "change-request": r"\b(?:request\w*|pending)\b",
        "change-approved": r"\b(?:approv\w*|authoris\w*)\b",
        "change-rejected": r"\b(?:reject\w*|declin\w*)\b",
    },
    "INC": {
        "incident-open": r"\b(?:ongoing|under investigation)\b",
        "incident-resolved": r"\b(?:resolv\w*|closed)\b",
    },
    "POL": {
        "policy-draft": r"\b(?:draft\w*|for comment)\b",
        "policy-final": r"\b(?:effective|in force)\b",
    },
}
_BUG_SECTIONS = re.compile(
    r"^[ \t]*(?:#+[ \t]*)?(Environment|Steps|Expected|Actual|Frequency)[ \t]*:?[ \t]*\r?$",
    re.I | re.M,
)


class TaskRun(NamedTuple):
    reused: bool
    verified: bool


@dataclass(frozen=True)
class TaskMetrics:
    task_id: str
    reused: bool
    verified: bool
    tool_calls: int
    model_requests: int
    input_tokens: int | None
    missing_input_usage: int
    elapsed_seconds: float
    task_reuse_seconds: float
    content_reuse_seconds: float


def _text(record: Record, field: str) -> str:
    value = record[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty text in {field}")
    return value


def _document_key(title: str, body: str) -> tuple[str, str] | None:
    identifiers = set(_DOC_ID.findall(title.upper()))
    if len(identifiers) != 1:
        return None
    identifier = identifiers.pop()
    family = identifier.split("-", 1)[0]
    if family == "REL":
        return identifier, "release-notes"

    body = common.norm_text(body)
    categories = [
        category for category, pattern in _DOC_STATUS[family].items() if re.search(pattern, body)
    ]
    if len(categories) == 1:
        return identifier, categories[0]
    return None


def _bug_story(record: Record) -> tuple[str, ...]:
    sections = _BUG_SECTIONS.split(_text(record, "body"))
    actual = [
        common.norm_text(body)
        for heading, body in zip(sections[1::2], sections[2::2])
        if heading.lower() == "actual"
    ]
    if len(actual) == 1 and actual[0]:
        return "actual", actual[0]
    return (
        "full",
        *(common.norm_text(_text(record, field)) for field in _TEXT_FIELDS["bugs"]),
    )


def _venue_aliases(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    database = json.loads(path.read_text(encoding="utf-8"))
    return {
        common.norm_text(alias): common.norm_text(venue["abbrev"][0])
        for venue in database["venues"]
        for alias in (venue["name"], *venue["abbrev"])
    }


class TaskReusePolicy:
    """One incremental index per dataset, seeded from env/history.jsonl."""

    def __init__(
        self,
        dataset: str,
        history_path: str | Path | None = None,
        *,
        min_similarity: float = 0.55,
    ) -> None:
        if dataset not in _CORPUS_DATASETS | {"tickets", "bugs", "docs", "citations"}:
            raise ValueError(f"Unsupported dataset {dataset!r}")
        if not 0 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between 0 and 1")
        self.dataset = dataset
        self.min_similarity = min_similarity
        self._index = LSHIndex()
        self._keys: dict[str, tuple] = {}
        self._answers: dict[tuple, Record | None] = {}
        self._lock = Lock()

        path = Path(history_path) if history_path is not None else (
            Path(__file__).parent / "datasets" / dataset / "env" / "history.jsonl"
        )
        self._aliases = _venue_aliases(path.with_name("db.json")) if dataset == "citations" else {}
        first_document_ids: dict[tuple, str] = {}
        for record in common.load_jsonl(path):
            features = self._features(record)
            if features is None:
                continue
            key, description = features
            record_id = _text(record, "hid").strip()
            if dataset == "docs":
                category = _text(record, "category").strip().lower()
                if category != key[1]:
                    continue
                history_id = first_document_ids.setdefault(key, record_id.upper())
                answer = {"category": category, "duplicate_of": history_id}
            elif dataset in _ANSWER_FIELDS:
                answer = {field: record[field] for field in _ANSWER_FIELDS[dataset]}
            else:
                answer = record["verdict" if dataset == "citations" else "answer"]
            self._store(record_id, key, description, answer)

    def _key(self, record: Record) -> tuple | None:
        if self.dataset in _CORPUS_DATASETS:
            target = record["target"]
            if target is not None:
                target = _text(record, "target").strip().casefold()
            return (
                common.norm_code(_text(record, "scenario")),
                common.norm_text(_text(record, "kind")),
                target,
            )

        if self.dataset == "tickets":
            # Section order and wrapping are cosmetic, but the cue's words must match.
            paragraphs = re.split(r"\r?\n[ \t]*\r?\n", _text(record, "body"))
            story = tuple(sorted(common.norm_text(part) for part in paragraphs if part.strip()))
            return (
                common.norm_text(_text(record, "product")),
                common.norm_code(_text(record, "error_code")),
                common.norm_text(_text(record, "platform")),
                common.norm_text(_text(record, "subject")),
                story,
            )

        if self.dataset == "bugs":
            return (
                _text(record, "exception").rsplit(".", 1)[-1].strip().lower(),
                common.norm_frame(_text(record, "top_frame")),
                common.norm_version(_text(record, "version")),
                _bug_story(record),
            )

        if self.dataset == "docs":
            return _document_key(_text(record, "title"), _text(record, "body"))

        citation = record["citation"]
        authors = citation["authors"]
        year = str(citation["year"]).strip()
        if not isinstance(authors, list) or not all(isinstance(name, str) for name in authors):
            return None
        if not year.isdecimal():
            return None
        has_et_al = bool(authors and common.norm_text(authors[-1]) == "et al")
        author_pairs = tuple(
            common.norm_author(name) for name in (authors[:-1] if has_et_al else authors)
        )
        venue = common.norm_text(_text(citation, "venue"))
        return (
            common.norm_doi(citation.get("doi")),
            common.norm_title(_text(citation, "title")),
            author_pairs,
            has_et_al,
            self._aliases.get(venue, venue),
            year,
        )

    def _features(self, record: Record) -> tuple[tuple, str] | None:
        try:
            key = self._key(record)
            fields = _TEXT_FIELDS.get(self.dataset, ("subject", "body"))
            description = "\n".join(_text(record, field) for field in fields)
        except (KeyError, TypeError, ValueError):
            return None
        return (key, description) if key is not None else None

    def _store(self, record_id: str, key: tuple, description: str, answer: Record) -> None:
        if not isinstance(answer, dict) or not answer:
            return
        signature = text_signature(description)
        with self._lock:
            if record_id in self._keys and self._keys[record_id] != key:
                return
            self._index.add(record_id, signature)
            self._keys[record_id] = key
            if self._answers.setdefault(key, deepcopy(answer)) != answer:
                self._answers[key] = None

    def lookup(self, task: Record) -> Record | None:
        """Return a verified answer when an LSH hit also passes validation."""
        features = self._features(task)
        if features is None:
            return None
        key, description = features
        with self._lock:
            answer = self._answers.get(key)
            if answer is None:
                return None
            signature = text_signature(description)
            candidates = self._index.query(signature, min_similarity=self.min_similarity)
            if any(self._keys[record_id] == key for record_id, _ in candidates):
                return deepcopy(answer)
        return None

    def record_result(self, task: Record, answer: Record, *, verified: bool) -> None:
        """Index an agent-generated answer once its verifier has passed it."""
        if verified is not True or not isinstance(answer, dict):
            return
        features = self._features(task)
        record_id = task.get("tid")
        if features is None or not isinstance(record_id, str) or not record_id.strip():
            return
        key, description = features
        if self.dataset == "docs":
            category = answer.get("category")
            if not isinstance(category, str) or category.strip().lower() != key[1]:
                return
            duplicate = answer.get("duplicate_of")
            history_id = None if common.null_ish(duplicate) else str(duplicate).strip().upper()
            answer = {"category": category.strip().lower(), "duplicate_of": history_id}
        elif self.dataset in _ANSWER_FIELDS:
            answer = {field: answer[field] for field in _ANSWER_FIELDS[self.dataset]}
        self._store(record_id, key, description, answer)

    def run_task(
        self,
        task: Record,
        workdir: str | Path,
        *,
        run_agent: Callable[[], object],
        verify_answer: Callable[[str, Path], bool],
    ) -> TaskRun:
        """Run in the prepared workdir, then call verify_answer(task_id, answer_path)."""
        result, _ = _run_task(task, workdir, run_agent, verify_answer, self)
        return result


def _run_task(
    task: Record,
    workdir: str | Path,
    run_agent: Callable[[], object],
    verify_answer: Callable[[str, Path], bool],
    policy: TaskReusePolicy | None,
) -> tuple[TaskRun, float]:
    task_id = _text(task, "tid")
    answer_path = Path(workdir) / "answer.json"
    reuse_seconds = 0.0
    answer = None
    if policy is not None:
        start = perf_counter()
        answer = policy.lookup(task)
        reuse_seconds = perf_counter() - start

    if answer is None:
        # A failed agent run should never be credited for an old answer.json.
        answer_path.unlink(missing_ok=True)
        run_agent()
    else:
        answer_path.write_text(json.dumps(answer, ensure_ascii=False) + "\n", encoding="utf-8")

    verified = verify_answer(task_id, answer_path) is True
    if verified and answer is None and policy is not None:
        start = perf_counter()
        generated = json.loads(answer_path.read_text(encoding="utf-8"))
        policy.record_result(task, generated, verified=True)
        reuse_seconds += perf_counter() - start
    return TaskRun(reused=answer is not None, verified=verified), reuse_seconds


def measure_task(
    task: Record,
    workdir: str | Path,
    prompt: str,
    *,
    verify_answer: Callable[[str, Path], bool],
    task_policy: TaskReusePolicy | None = None,
    content_reuse: ContentReuse | None = None,
    **harness_options: Any,
) -> TaskMetrics:
    """Measure a prepared Spartacus task with either, both, or neither reuse layer."""
    task_id = _text(task, "tid")
    model_requests = input_tokens = missing_input_usage = tool_calls = 0
    content_before = content_reuse.processing_seconds if content_reuse is not None else 0.0
    harness_options.setdefault("model", "gemini-3.5-flash-lite")
    on_event = harness_options.pop("on_event", None)

    def record_event(kind, payload):
        nonlocal tool_calls
        if kind == "tool_start":
            tool_calls += 1
        if on_event is not None:
            on_event(kind, payload)

    def run_agent():
        from spartacus import Harness, provider

        harness = Harness(workdir=str(workdir), on_event=record_event, **harness_options)
        if content_reuse is not None:
            content_reuse.attach(harness)
        complete = provider.complete
        run_thread = get_ident()

        def record_request(*args, **kwargs):
            nonlocal model_requests, input_tokens, missing_input_usage
            if get_ident() != run_thread:
                return complete(*args, **kwargs)
            model_requests += 1
            reply = complete(*args, **kwargs)
            count = (reply.get("usage") or {}).get("input")
            if type(count) is int and count > 0:
                input_tokens += count
            else:
                missing_input_usage += 1
            return reply

        provider.complete = record_request
        try:
            harness.run(prompt)
        finally:
            provider.complete = complete

    # provider.complete is shared by the agent loop and context compaction.
    with _MEASUREMENT_LOCK:
        start = perf_counter()
        result, task_reuse_seconds = _run_task(task, workdir, run_agent, verify_answer, task_policy)
        elapsed_seconds = perf_counter() - start
    content_seconds = (
        content_reuse.processing_seconds - content_before if content_reuse is not None else 0.0
    )
    return TaskMetrics(
        task_id=task_id,
        reused=result.reused,
        verified=result.verified,
        tool_calls=tool_calls,
        model_requests=model_requests,
        input_tokens=None if missing_input_usage else input_tokens,
        missing_input_usage=missing_input_usage,
        elapsed_seconds=elapsed_seconds,
        task_reuse_seconds=task_reuse_seconds,
        content_reuse_seconds=content_seconds,
    )
