"""Abbreviate repeated tool results against earlier full results in the conversation."""

from __future__ import annotations

import json
from collections.abc import Iterator
from difflib import SequenceMatcher
from time import perf_counter
from typing import TYPE_CHECKING, Any, NamedTuple

from .minhash import LSHIndex, text_signature

if TYPE_CHECKING:
    from spartacus import Harness

Message = dict[str, Any]
_MAX_DIFF_CANDIDATES = 3


class _Anchor(NamedTuple):
    label: str
    lines: list[str]


def _describe_changes(anchor: _Anchor, lines: list[str]) -> str:
    """Encode edits with base line numbers and exact replacement text."""
    patch = [f"[reuse] Use {anchor.label} with these edits. Line numbers refer to that output."]
    matcher = SequenceMatcher(None, anchor.lines, lines)
    for operation, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if operation == "equal":
            continue
        replacement = json.dumps("".join(lines[new_start:new_end]), ensure_ascii=False)
        patch.append(
            f"At line {old_start + 1} replace {old_end - old_start} line(s) with {replacement}"
        )
    return "\n".join(patch)


class ContentReuse:
    """Maintain a reusable view of one agent trajectory's tool output."""

    def __init__(
        self,
        *,
        min_similarity: float = 0.70,
        min_savings: float = 0.20,
        min_chars: int = 256,
    ) -> None:
        if not 0 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between 0 and 1")
        if not 0 < min_savings < 1:
            raise ValueError("min_savings must be between 0 and 1, exclusive")
        if min_chars < 1:
            raise ValueError("min_chars must be positive")
        self.min_similarity = min_similarity
        self.min_savings = min_savings
        self.min_chars = min_chars
        self.processing_seconds = 0.0
        self._reset()

    def _reset(self) -> None:
        self._index = LSHIndex()
        self._anchors: dict[str, _Anchor] = {}
        self._exact: dict[str, _Anchor] = {}
        self._originals: list[Message] = []
        self._view: list[Message] = []
        self._raw_by_replacement: dict[int, Message] = {}
        self._pending_calls: Iterator[dict[str, Any]] = iter(())
        self._tool_results = 0

    def _abbreviate(self, result_id: str, label: str, text: str) -> str:
        if len(text) < self.min_chars or text.startswith(("[reuse]", "ERROR:", "BLOCKED:")):
            return text

        limit = len(text) * (1 - self.min_savings)
        identical = self._exact.get(text)
        if identical is not None:
            reference = f"[reuse] Identical to {identical.label}."
            return reference if len(reference) <= limit else text

        signature = text_signature(text, mask_numbers=True)
        lines = text.splitlines(keepends=True)
        candidates = self._index.query(signature, min_similarity=self.min_similarity)
        best = None
        for candidate_id, _ in candidates[:_MAX_DIFF_CANDIDATES]:
            patch = _describe_changes(self._anchors[candidate_id], lines)
            if len(patch) <= limit and (best is None or len(patch) < len(best)):
                best = patch
        if best is not None:
            return best

        anchor = _Anchor(label, lines)
        self._index.add(result_id, signature)
        self._anchors[result_id] = anchor
        self._exact[text] = anchor
        return text

    def prepare_messages(self, messages: list[Message]) -> list[Message]:
        """Build the model-facing view from the original, currently visible messages."""
        if len(messages) < len(self._originals) or any(
            before is not current for before, current in zip(self._originals, messages)
        ):
            self._reset()

        for message in messages[len(self._originals) :]:
            rendered = message
            if message.get("role") == "assistant":
                self._pending_calls = iter(message.get("tool_calls") or ())
            elif message.get("role") == "tool":
                self._tool_results += 1
                call = next(self._pending_calls, {})
                original_text = message.get("text")
                if isinstance(original_text, str):
                    result_id = str(self._tool_results)
                    tool = message.get("name", "tool")
                    arguments = call.get("args")
                    path = arguments.get("path") if isinstance(arguments, dict) else None
                    source = tool
                    if isinstance(path, str):
                        source = f"{tool} {json.dumps(path, ensure_ascii=False)}"
                    label = f"earlier tool result #{result_id} ({source})"
                    text = self._abbreviate(result_id, label, original_text)
                    if text != original_text:
                        rendered = {**message, "text": text}
                        self._raw_by_replacement[id(rendered)] = message
            self._originals.append(message)
            self._view.append(rendered)
        return self._view.copy()

    def attach(self, harness: Harness) -> None:
        """Install the view on one Spartacus instance before its first run."""
        before_turn = harness._before_turn

        def with_reuse(messages: list[Message]) -> list[Message]:
            # Give the harness raw output for compaction. If it drops a base,
            # prepare_messages rebuilds the view from the surviving originals.
            start = perf_counter()
            originals = [
                self._raw_by_replacement.get(id(message), message) for message in messages
            ]
            restore_seconds = perf_counter() - start
            retained = before_turn(originals)
            start = perf_counter()
            view = self.prepare_messages(retained)
            self.processing_seconds += restore_seconds + (perf_counter() - start)
            return view

        harness._before_turn = with_reuse
