"""Optimized context strategy: observation masking, working memory pinboard, and summarization."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any

from mini_agent.context.baseline import (
    AtomicUnit,
    estimate_message_tokens,
    estimate_messages_tokens,
    partition_messages,
)
from mini_agent.schemas import ContextMetrics, StrategyName, WorkingMemory
from mini_agent.trace.pricing import estimate_tokens

_TEST_TOOL_NAMES = {
    "run_command",
    "run_shell",
    "parse_pytest_output",
    "mcp__builtin__parse_pytest_output",
}
_TEST_CMD_RE = re.compile(r"\b(pytest|unittest|test|tests)\b", re.IGNORECASE)
_ERROR_PATTERNS = (
    "[ToolError:",
    "[UnexpectedError:",
    "Traceback (most recent call last)",
    "AssertionError",
    "FAILED",
    "ERROR:",
    "SyntaxError",
    "TypeError",
    "ValueError",
    "ImportError",
    "ModuleNotFoundError",
    "PermissionError",
)


def _collapse_ws(text: str, limit: int = 60) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def _looks_like_error(content: str) -> bool:
    if any(marker in content for marker in _ERROR_PATTERNS):
        return True
    lowered = content.lower()
    if "exit_code=" in lowered and "exit_code=0" not in lowered:
        return True
    if "exit code:" in lowered and "exit code: 0" not in lowered:
        return True
    return False


def _parse_call_lookup(unit: AtomicUnit) -> dict[str, tuple[str, dict[str, Any]]]:
    lookup: dict[str, tuple[str, dict[str, Any]]] = {}
    if not unit.messages:
        return lookup
    first = unit.messages[0]
    if first.get("role") != "assistant":
        return lookup
    for call in first.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        call_id = str(call.get("id") or "")
        func = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(func.get("name") or "")
        raw_args = func.get("arguments", {})
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            try:
                decoded = json.loads(raw_args)
                args = decoded if isinstance(decoded, dict) else {}
            except json.JSONDecodeError:
                args = {}
        else:
            args = {}
        if call_id:
            lookup[call_id] = (name, args)
    return lookup


def _is_test_observation(tool_name: str, args: dict[str, Any], content: str) -> bool:
    if tool_name in _TEST_TOOL_NAMES or tool_name.endswith("parse_pytest_output"):
        if tool_name in {"run_command", "run_shell"}:
            cmd = str(args.get("cmd") or args.get("command") or "")
            if _TEST_CMD_RE.search(cmd):
                return True
            if (
                "pytest" in content.lower()
                or "passed" in content.lower()
                or "failed" in content.lower()
            ):
                return True
            return False
        return True
    return False


def _format_folded_observation(tool_name: str, args: dict[str, Any], content: str) -> str:
    sha = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:8]
    line_count = content.count("\n") + (1 if content else 0)
    char_count = len(content)
    status = "error" if _looks_like_error(content) else "ok"

    parts: list[str] = [f"tool={tool_name or 'unknown'}"]
    path = args.get("path") or args.get("file_path")
    if path:
        parts.append(f"path={_collapse_ws(str(path), 64)}")
    start_line = args.get("start_line")
    end_line = args.get("end_line")
    if start_line is not None or end_line is not None:
        parts.append(f"range={start_line or 1}-{end_line or 'eof'}")
    for key in ("pattern", "query", "symbol", "cmd", "command"):
        if args.get(key):
            parts.append(f"{key}={_collapse_ws(str(args[key]), 40)!r}")
            break
    parts.append(f"lines={line_count}")
    parts.append(f"chars={char_count}")
    parts.append(f"sha={sha}")
    parts.append(f"status={status}")
    return f"[folded {' '.join(parts)}]"


def _format_working_memory(memory: WorkingMemory) -> str | None:
    sections: list[str] = []
    if memory.modified_files:
        files = memory.modified_files[-15:]
        sections.append(f"Modified files: {', '.join(files)}")
    if memory.last_test_summary.strip():
        sections.append(f"Last test status: {_collapse_ws(memory.last_test_summary, 280)}")
    if memory.key_symbols:
        symbols = memory.key_symbols[-20:]
        sections.append(f"Key symbols: {', '.join(symbols)}")
    if memory.failed_attempts:
        attempts = memory.failed_attempts[-6:]
        bullet_lines = "\n".join(f"- {_collapse_ws(item, 140)}" for item in attempts)
        sections.append(f"Failed attempts (avoid repeating):\n{bullet_lines}")
    if memory.summary.strip():
        sections.append(f"Progress note: {_collapse_ws(memory.summary, 320)}")
    if not sections:
        return None
    return "[Working Memory]\n" + "\n".join(sections)


def _summarize_unit(index: int, unit: AtomicUnit) -> str:
    if not unit.messages:
        return f"- Turn {index}: (empty)"
    first = unit.messages[0]
    role = first.get("role")
    if role == "assistant" and first.get("tool_calls"):
        lookup = _parse_call_lookup(unit)
        actions: list[str] = []
        for msg in unit.messages[1:]:
            if msg.get("role") != "tool":
                continue
            call_id = str(msg.get("tool_call_id") or "")
            tool_name, args = lookup.get(call_id, (str(msg.get("name") or "tool"), {}))
            target = (
                args.get("path")
                or args.get("file_path")
                or args.get("symbol")
                or args.get("pattern")
                or args.get("cmd")
                or args.get("command")
                or ""
            )
            content = str(msg.get("content") or "")
            outcome = "err" if _looks_like_error(content) else "ok"
            if target:
                actions.append(f"{tool_name}({_collapse_ws(str(target), 32)})->{outcome}")
            else:
                actions.append(f"{tool_name}()->{outcome}")
        if not actions:
            thought = _collapse_ws(str(first.get("content") or ""), 80)
            return f"- Turn {index}: {thought or 'assistant tool_calls'}"
        return f"- Turn {index}: " + "; ".join(actions)

    content = _collapse_ws(str(first.get("content") or ""), 90)
    return f"- Turn {index} ({role}): {content}"


def _build_progress_summary_message(
    evicted: list[AtomicUnit], max_tokens: int
) -> dict[str, Any] | None:
    if not evicted or max_tokens <= 8:
        return None

    header = f"[Progress Summary: {len(evicted)} earlier turn(s) compacted]"
    lines = [_summarize_unit(i + 1, unit) for i, unit in enumerate(evicted)]

    # Keep the newest lines first if summary itself exceeds max_tokens.
    chosen: list[str] = []
    used = estimate_tokens(header) + 4
    for line in reversed(lines):
        line_tokens = estimate_tokens(line) + 1
        if used + line_tokens > max_tokens:
            break
        chosen.append(line)
        used += line_tokens
    chosen.reverse()

    if chosen:
        if len(chosen) < len(lines):
            omitted = len(lines) - len(chosen)
            body = "\n".join([header, f"- ({omitted} oldest turn(s) omitted)", *chosen])
        else:
            body = "\n".join([header, *chosen])
    else:
        body = header

    msg = {"role": "system", "content": body}
    if estimate_message_tokens(msg) > max_tokens:
        short_msg = {"role": "system", "content": f"[Compacted {len(evicted)} earlier turn(s)]"}
        if estimate_message_tokens(short_msg) <= max_tokens:
            return short_msg
        return None
    return msg


def _truncate_text_head_tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars or max_chars <= 40:
        return text[: max(0, max_chars)]
    marker = f"\n...[truncated {len(text) - max_chars} chars]...\n"
    usable = max(20, max_chars - len(marker))
    head_len = int(usable * 0.7)
    tail_len = usable - head_len
    return text[:head_len] + marker + (text[-tail_len:] if tail_len > 0 else "")


def _fit_single_unit_to_budget(unit: AtomicUnit, budget_tokens: int) -> AtomicUnit | None:
    """Trim oversized tool outputs inside a single newest unit while keeping atomic pairing."""
    if unit.tokens <= budget_tokens:
        return unit
    if budget_tokens < 40:
        return None

    trimmed_msgs = copy.deepcopy(unit.messages)
    tool_indices = [i for i, m in enumerate(trimmed_msgs) if m.get("role") == "tool"]
    if not tool_indices:
        return None

    non_tool_tokens = sum(
        estimate_message_tokens(m) for i, m in enumerate(trimmed_msgs) if i not in tool_indices
    )
    remaining_for_tools = budget_tokens - non_tool_tokens
    if remaining_for_tools < len(tool_indices) * 16:
        return None

    per_tool_tokens = remaining_for_tools // len(tool_indices)
    # Conservative char estimate (~2.5 chars/token to handle mixed ASCII/CJK safely).
    char_cap = max(60, int((per_tool_tokens - 6) * 2.5))
    for i in tool_indices:
        content = str(trimmed_msgs[i].get("content") or "")
        trimmed_msgs[i]["content"] = _truncate_text_head_tail(content, char_cap)

    candidate = AtomicUnit(messages=trimmed_msgs)
    # Iteratively tighten if dense CJK pushed token count slightly over budget.
    while candidate.tokens > budget_tokens and char_cap > 40:
        char_cap = int(char_cap * 0.75)
        for i in tool_indices:
            content = str(unit.messages[i].get("content") or "")
            trimmed_msgs[i]["content"] = _truncate_text_head_tail(content, char_cap)
        candidate = AtomicUnit(messages=trimmed_msgs)

    return candidate if candidate.tokens <= budget_tokens else None


def _inject_after_system(
    pinned_head: list[dict[str, Any]], extra_messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if not extra_messages:
        return list(pinned_head)
    insert_at = 0
    while insert_at < len(pinned_head) and pinned_head[insert_at].get("role") == "system":
        insert_at += 1
    return pinned_head[:insert_at] + extra_messages + pinned_head[insert_at:]


class OptimizedContextStrategy:
    """Observation masking + WorkingMemory pinboard + progress summarization for evicted turns."""

    name: StrategyName = "optimized"

    def __init__(
        self,
        *,
        keep_recent_units: int = 2,
        fold_min_chars: int = 240,
        max_summary_tokens: int = 400,
    ) -> None:
        if keep_recent_units < 0:
            raise ValueError("keep_recent_units must be nonnegative")
        if fold_min_chars < 0:
            raise ValueError("fold_min_chars must be nonnegative")
        if max_summary_tokens < 0:
            raise ValueError("max_summary_tokens must be nonnegative")
        self.keep_recent_units = keep_recent_units
        self.fold_min_chars = fold_min_chars
        self.max_summary_tokens = max_summary_tokens

    def build(
        self, messages: list[dict[str, Any]], memory: WorkingMemory, token_budget: int
    ) -> tuple[list[dict[str, Any]], ContextMetrics]:
        if token_budget < 0:
            raise ValueError("token_budget must be nonnegative")

        raw_tokens = estimate_messages_tokens(messages)
        pinned_head, units = partition_messages(messages)

        # Locate latest error and latest test output across all units so they stay intact.
        latest_error_key: tuple[int, int] | None = None
        latest_test_key: tuple[int, int] | None = None
        unit_lookups = [_parse_call_lookup(unit) for unit in units]

        for u_idx in range(len(units) - 1, -1, -1):
            lookup = unit_lookups[u_idx]
            for m_idx in range(len(units[u_idx].messages) - 1, -1, -1):
                msg = units[u_idx].messages[m_idx]
                if msg.get("role") != "tool":
                    continue
                content = str(msg.get("content") or "")
                call_id = str(msg.get("tool_call_id") or "")
                tool_name, args = lookup.get(call_id, (str(msg.get("name") or ""), {}))
                if latest_error_key is None and _looks_like_error(content):
                    latest_error_key = (u_idx, m_idx)
                if latest_test_key is None and _is_test_observation(tool_name, args, content):
                    latest_test_key = (u_idx, m_idx)
                if latest_error_key is not None and latest_test_key is not None:
                    break
            if latest_error_key is not None and latest_test_key is not None:
                break

        # Step 1: Fold verbose tool observations older than the most recent `keep_recent_units`.
        fold_cutoff = max(0, len(units) - self.keep_recent_units)
        folded_count = 0
        processed_units: list[AtomicUnit] = []

        for u_idx, unit in enumerate(units):
            if u_idx >= fold_cutoff:
                processed_units.append(unit)
                continue

            lookup = unit_lookups[u_idx]
            new_msgs: list[dict[str, Any]] = []
            for m_idx, msg in enumerate(unit.messages):
                if msg.get("role") != "tool":
                    new_msgs.append(msg)
                    continue

                if (u_idx, m_idx) in {latest_error_key, latest_test_key}:
                    new_msgs.append(msg)
                    continue

                content = str(msg.get("content") or "")
                if len(content) < self.fold_min_chars:
                    new_msgs.append(msg)
                    continue

                call_id = str(msg.get("tool_call_id") or "")
                tool_name, args = lookup.get(call_id, (str(msg.get("name") or ""), {}))
                folded_text = _format_folded_observation(tool_name, args, content)
                if estimate_tokens(folded_text) < estimate_tokens(content):
                    folded_msg = dict(msg)
                    folded_msg["content"] = folded_text
                    new_msgs.append(folded_msg)
                    folded_count += 1
                else:
                    new_msgs.append(msg)

            processed_units.append(AtomicUnit(messages=new_msgs))

        # Step 2: Prepare WorkingMemory pinboard immediately following system prompt.
        memory_text = _format_working_memory(memory)
        memory_msgs: list[dict[str, Any]] = (
            [{"role": "system", "content": memory_text}] if memory_text else []
        )
        head_with_memory = _inject_after_system(pinned_head, memory_msgs)
        base_tokens = estimate_messages_tokens(head_with_memory)

        # If base_tokens alone overflows a tiny budget, keep pinned_head without failing.
        pinned_tokens = estimate_messages_tokens(pinned_head)
        if memory_msgs and base_tokens > token_budget and pinned_tokens <= token_budget:
            # Drop pinboard only under extreme budget where almost no room remains.
            if token_budget - pinned_tokens < 32:
                memory_msgs = []
                head_with_memory = list(pinned_head)
                base_tokens = pinned_tokens

        # Step 3: Evict oldest units into a structured progress summary if over budget.
        surviving = list(processed_units)
        evicted: list[AtomicUnit] = []
        summary_msg: dict[str, Any] | None = None

        while surviving:
            summary_budget = min(
                self.max_summary_tokens,
                max(0, (token_budget - base_tokens) // 3),
            )
            summary_msg = (
                _build_progress_summary_message(evicted, summary_budget) if evicted else None
            )
            summary_tokens = estimate_message_tokens(summary_msg) if summary_msg else 0
            surviving_tokens = sum(u.tokens for u in surviving)

            if base_tokens + summary_tokens + surviving_tokens <= token_budget:
                break

            if len(surviving) == 1:
                room = token_budget - base_tokens - summary_tokens
                fitted = _fit_single_unit_to_budget(surviving[0], room)
                if fitted is not None:
                    surviving[0] = fitted
                    break
                evicted.append(surviving.pop(0))
                break

            evicted.append(surviving.pop(0))

        # Finalize progress summary for any evicted turns using available remaining room.
        if evicted:
            surviving_tokens = sum(u.tokens for u in surviving)
            available_for_summary = min(
                self.max_summary_tokens,
                max(0, token_budget - base_tokens - surviving_tokens),
            )
            summary_msg = _build_progress_summary_message(evicted, available_for_summary)

        extra_system_msgs = list(memory_msgs)
        if summary_msg is not None:
            extra_system_msgs.append(summary_msg)

        built = _inject_after_system(pinned_head, extra_system_msgs)
        for unit in surviving:
            built.extend(unit.messages)

        sent_tokens = estimate_messages_tokens(built)
        saved_tokens = max(0, raw_tokens - sent_tokens)
        metrics = ContextMetrics(
            raw_tokens=raw_tokens,
            sent_tokens=sent_tokens,
            saved_tokens=saved_tokens,
            folded_count=folded_count,
            summarized_turns=len(evicted),
        )
        return built, metrics
