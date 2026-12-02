"""Baseline FIFO context strategy and shared atomic message grouping primitives."""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mini_agent.schemas import ContextMetrics, StrategyName, WorkingMemory
from mini_agent.trace.pricing import estimate_tokens

_MESSAGE_FRAMING_TOKENS = 4


def estimate_message_tokens(message: dict[str, Any]) -> int:
    """Deterministically estimate token count for one OpenAI-format chat message."""
    tokens = _MESSAGE_FRAMING_TOKENS
    content = message.get("content")
    if isinstance(content, str):
        tokens += estimate_tokens(content)
    elif content is not None:
        tokens += estimate_tokens(json.dumps(content, ensure_ascii=False, sort_keys=True))

    tool_calls = message.get("tool_calls")
    if tool_calls:
        tokens += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False, sort_keys=True))

    name = message.get("name")
    if isinstance(name, str) and name:
        tokens += estimate_tokens(name)

    return tokens


def estimate_messages_tokens(messages: Sequence[dict[str, Any]]) -> int:
    """Sum token estimates across a sequence of chat messages."""
    return sum(estimate_message_tokens(msg) for msg in messages)


@dataclass
class AtomicUnit:
    """Indivisible turn unit keeping assistant(tool_calls) paired with all tool replies."""

    messages: list[dict[str, Any]]

    @property
    def tokens(self) -> int:
        return estimate_messages_tokens(self.messages)


def _extract_tool_call_ids(message: dict[str, Any]) -> list[str]:
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list):
        return []
    ids: list[str] = []
    for item in raw_calls:
        if isinstance(item, dict) and item.get("id"):
            ids.append(str(item["id"]))
    return ids


def partition_messages(
    messages: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[AtomicUnit]]:
    """Split messages into pinned prefix (leading system + first user) and atomic units.

    Always deep-copies message dicts so callers' conversation histories are never mutated.
    Any orphan ``role='tool'`` messages lacking a preceding matching ``assistant(tool_calls)``
    are discarded so downstream API requests never fail with HTTP 400.
    """
    copied = [copy.deepcopy(msg) for msg in messages]
    pinned_head: list[dict[str, Any]] = []
    idx = 0
    total = len(copied)

    # Pin leading system message(s).
    while idx < total and copied[idx].get("role") == "system":
        pinned_head.append(copied[idx])
        idx += 1

    # Pin the initial user task immediately after system prompt(s).
    if idx < total and copied[idx].get("role") == "user":
        pinned_head.append(copied[idx])
        idx += 1

    units: list[AtomicUnit] = []
    while idx < total:
        msg = copied[idx]
        role = msg.get("role")

        if role == "assistant" and msg.get("tool_calls"):
            expected_ids = set(_extract_tool_call_ids(msg))
            group = [msg]
            idx += 1
            while idx < total and copied[idx].get("role") == "tool":
                reply = copied[idx]
                reply_id = reply.get("tool_call_id")
                if expected_ids and (reply_id is None or str(reply_id) not in expected_ids):
                    break
                group.append(reply)
                idx += 1
            units.append(AtomicUnit(messages=group))
            continue

        if role == "tool":
            # Drop orphan tool messages to preserve the atomic pairing invariant.
            idx += 1
            continue

        units.append(AtomicUnit(messages=[msg]))
        idx += 1

    return pinned_head, units


def validate_atomic_pairing(messages: Sequence[dict[str, Any]]) -> bool:
    """Return True iff every tool reply matches a preceding assistant(tool_calls) cleanly."""
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        role = msg.get("role")
        if role == "tool":
            return False
        if role == "assistant" and msg.get("tool_calls"):
            expected_ids = _extract_tool_call_ids(msg)
            expected_set = set(expected_ids)
            seen_ids: set[str] = set()
            idx += 1
            while idx < total and messages[idx].get("role") == "tool":
                reply_id = messages[idx].get("tool_call_id")
                if reply_id is None or str(reply_id) not in expected_set:
                    return False
                seen_ids.add(str(reply_id))
                idx += 1
            if expected_set and seen_ids != expected_set:
                return False
            continue
        idx += 1
    return True


class BaselineContextStrategy:
    """Fixed-budget FIFO truncation over atomic interaction units with raw tool outputs."""

    name: StrategyName = "baseline"

    def build(
        self, messages: list[dict[str, Any]], memory: WorkingMemory, token_budget: int
    ) -> tuple[list[dict[str, Any]], ContextMetrics]:
        del memory  # Baseline intentionally ignores WorkingMemory pinboards.
        if token_budget < 0:
            raise ValueError("token_budget must be nonnegative")

        raw_tokens = estimate_messages_tokens(messages)
        pinned_head, units = partition_messages(messages)

        head_tokens = estimate_messages_tokens(pinned_head)
        surviving = list(units)
        unit_tokens = [unit.tokens for unit in surviving]
        total_tokens = head_tokens + sum(unit_tokens)

        # Evict oldest atomic units FIFO until the context fits within budget.
        while surviving and total_tokens > token_budget:
            surviving.pop(0)
            total_tokens -= unit_tokens.pop(0)

        built: list[dict[str, Any]] = list(pinned_head)
        for unit in surviving:
            built.extend(unit.messages)

        sent_tokens = estimate_messages_tokens(built)
        saved_tokens = max(0, raw_tokens - sent_tokens)
        metrics = ContextMetrics(
            raw_tokens=raw_tokens,
            sent_tokens=sent_tokens,
            saved_tokens=saved_tokens,
            folded_count=0,
            summarized_turns=0,
        )
        return built, metrics
