"""Unit tests for BaselineContextStrategy and OptimizedContextStrategy."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from mini_agent.context import (
    BaselineContextStrategy,
    ContextStrategy,
    OptimizedContextStrategy,
    WorkingMemory,
    estimate_messages_tokens,
    validate_atomic_pairing,
)


def _make_turn(
    turn_id: int,
    calls: list[tuple[str, dict[str, Any], str]],
    *,
    thought: str = "",
) -> list[dict[str, Any]]:
    tool_calls = []
    tool_replies = []
    for idx, (name, args, output) in enumerate(calls, start=1):
        cid = f"call_t{turn_id}_{idx}"
        tool_calls.append(
            {
                "id": cid,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
        tool_replies.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "name": name,
                "content": output,
            }
        )
    assistant_msg = {
        "role": "assistant",
        "content": thought or f"Turn {turn_id} reasoning",
        "tool_calls": tool_calls,
    }
    return [assistant_msg, *tool_replies]


def _make_conversation(turns: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Fix pagination off-by-one bug and verify with pytest."},
    ]
    for turn_msgs in turns:
        messages.extend(turn_msgs)
    return messages


def test_strategies_satisfy_protocol_and_names() -> None:
    baseline = BaselineContextStrategy()
    optimized = OptimizedContextStrategy()
    assert isinstance(baseline, ContextStrategy)
    assert isinstance(optimized, ContextStrategy)
    assert baseline.name == "baseline"
    assert optimized.name == "optimized"


@pytest.mark.parametrize("strategy", [BaselineContextStrategy(), OptimizedContextStrategy()])
def test_build_does_not_mutate_inputs(strategy: ContextStrategy) -> None:
    history = _make_conversation(
        [
            _make_turn(1, [("read_file", {"path": "a.py"}, "x = 1\n" * 200)]),
            _make_turn(2, [("read_file", {"path": "b.py"}, "y = 2\n" * 200)]),
            _make_turn(3, [("read_file", {"path": "c.py"}, "z = 3\n" * 200)]),
            _make_turn(4, [("run_command", {"cmd": "pytest -q"}, "3 passed in 0.12s")]),
        ]
    )
    memory = WorkingMemory(
        modified_files=["a.py"],
        last_test_summary="3 passed",
        key_symbols=["paginate"],
        failed_attempts=["turn 1: wrong offset"],
    )
    history_snapshot = copy.deepcopy(history)
    memory_snapshot = memory.model_copy(deep=True)

    strategy.build(history, memory, token_budget=600)

    assert history == history_snapshot
    assert memory == memory_snapshot


@pytest.mark.parametrize("strategy", [BaselineContextStrategy(), OptimizedContextStrategy()])
@pytest.mark.parametrize("budget", [60, 150, 300, 700, 1500, 4000])
def test_atomic_grouping_invariant_across_budgets_and_multi_tool_calls(
    strategy: ContextStrategy, budget: int
) -> None:
    history = _make_conversation(
        [
            _make_turn(
                1,
                [
                    ("list_files", {}, "\n".join(f"mod_{i}.py" for i in range(60))),
                    ("read_file", {"path": "mod_1.py"}, "def f1():\n    return 1\n" * 40),
                ],
            ),
            _make_turn(
                2,
                [
                    ("search_code", {"pattern": "paginate"}, "mod_2.py:10: def paginate()\n" * 40),
                    ("read_file", {"path": "mod_2.py"}, "def paginate(items, page):\n" * 45),
                    ("read_file", {"path": "mod_3.py"}, "class Helper:\n    pass\n" * 45),
                ],
            ),
            _make_turn(
                3,
                [("replace_in_file", {"path": "mod_2.py"}, "Updated mod_2.py successfully.")],
            ),
            _make_turn(
                4,
                [
                    (
                        "run_command",
                        {"cmd": "pytest -q"},
                        "FAILED test_page.py::test_last_page\n" * 5,
                    )
                ],
            ),
        ]
    )
    memory = WorkingMemory(modified_files=["mod_2.py"], key_symbols=["paginate"])

    built, metrics = strategy.build(history, memory, token_budget=budget)

    assert validate_atomic_pairing(built) is True
    assert built[0]["role"] == "system"
    assert any(m["role"] == "user" and "Fix pagination" in m["content"] for m in built)
    assert metrics.raw_tokens == estimate_messages_tokens(history)
    assert metrics.sent_tokens == estimate_messages_tokens(built)
    assert metrics.saved_tokens == max(0, metrics.raw_tokens - metrics.sent_tokens)

    # Every surviving assistant(tool_calls) must retain ALL of its replies.
    for idx, msg in enumerate(built):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            expected_ids = {tc["id"] for tc in msg["tool_calls"]}
            actual_ids = set()
            cursor = idx + 1
            while cursor < len(built) and built[cursor].get("role") == "tool":
                actual_ids.add(built[cursor]["tool_call_id"])
                cursor += 1
            assert actual_ids == expected_ids


@pytest.mark.parametrize("strategy", [BaselineContextStrategy(), OptimizedContextStrategy()])
def test_orphan_tool_messages_are_sanitized(strategy: ContextStrategy) -> None:
    # Regression test mirroring v0's test_context_compaction with orphan tool messages.
    malformed = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        *[{"role": "tool", "content": "x" * 2000, "tool_call_id": str(i)} for i in range(6)],
    ]
    built, metrics = strategy.build(malformed, WorkingMemory(), token_budget=500)
    assert validate_atomic_pairing(built) is True
    assert all(m["role"] != "tool" for m in built)
    assert metrics.sent_tokens <= 500
    assert metrics.saved_tokens > 0


def test_baseline_fifo_evicts_oldest_units_and_keeps_raw_tool_outputs() -> None:
    large_a = "A_CONTENT_" + ("alpha " * 160)
    large_b = "B_CONTENT_" + ("beta " * 160)
    large_c = "C_CONTENT_" + ("gamma " * 160)
    history = _make_conversation(
        [
            _make_turn(1, [("read_file", {"path": "a.py"}, large_a)]),
            _make_turn(2, [("read_file", {"path": "b.py"}, large_b)]),
            _make_turn(3, [("read_file", {"path": "c.py"}, large_c)]),
        ]
    )
    strategy = BaselineContextStrategy()
    # Choose a budget big enough for head + 1 or 2 units, but smaller than all 3.
    raw = estimate_messages_tokens(history)
    budget = raw - 200

    built, metrics = strategy.build(history, WorkingMemory(), token_budget=budget)
    assert validate_atomic_pairing(built) is True
    assert metrics.sent_tokens <= budget
    assert metrics.folded_count == 0
    assert metrics.summarized_turns == 0
    assert metrics.saved_tokens > 0

    joined = "\n".join(str(m.get("content", "")) for m in built)
    assert "A_CONTENT_" not in joined
    assert large_c in joined  # Raw verbose output preserved intact.


def test_optimized_folds_old_observations_but_preserves_recent_and_latest_error_and_test() -> None:
    old_read = "OLD_FILE_BODY\n" + ("def helper(): return 42\n" * 60)
    old_error = "Traceback (most recent call last):\nValueError: old superseded error\n" + (
        "stack frame detail\n" * 25
    )
    latest_error = "[ToolError:replace_in_file] target not unique in page.py\n" + (
        "diagnostic line\n" * 25
    )
    latest_test = "tests/test_page.py .. 2 passed in 0.14s\n" + (
        "pytest verbose passed line\n" * 25
    )
    recent_read_1 = "RECENT_ONE\n" + ("recent code 1\n" * 40)
    recent_read_2 = "RECENT_TWO\n" + ("recent code 2\n" * 40)

    history = _make_conversation(
        [
            _make_turn(
                1,
                [("read_file", {"path": "legacy.py", "start_line": 1, "end_line": 60}, old_read)],
            ),
            _make_turn(2, [("run_command", {"cmd": "pytest -q"}, old_error)]),
            _make_turn(3, [("replace_in_file", {"path": "page.py"}, latest_error)]),
            _make_turn(4, [("run_command", {"cmd": "pytest tests/test_page.py"}, latest_test)]),
            _make_turn(5, [("read_file", {"path": "recent1.py"}, recent_read_1)]),
            _make_turn(6, [("read_file", {"path": "recent2.py"}, recent_read_2)]),
        ]
    )
    memory = WorkingMemory(
        modified_files=["page.py"],
        last_test_summary="1 failed: test_bounds",
        key_symbols=["paginate", "clamp_page"],
        failed_attempts=["turn 3: replace_in_file(page.py) -> target not unique"],
        summary="narrowed down off-by-one",
    )

    strategy = OptimizedContextStrategy(keep_recent_units=2)
    built, metrics = strategy.build(history, memory, token_budget=6000)

    assert validate_atomic_pairing(built) is True
    # WorkingMemory pinboard injected immediately after system prompt.
    assert built[0]["role"] == "system"
    assert built[1]["role"] == "system"
    assert "[Working Memory]" in built[1]["content"]
    assert "page.py" in built[1]["content"]
    assert "paginate" in built[1]["content"]
    assert "1 failed: test_bounds" in built[1]["content"]
    assert "target not unique" in built[1]["content"]

    tool_contents = [m["content"] for m in built if m["role"] == "tool"]
    # Turn 1 (old read) and Turn 2 (superseded old error/test) must be folded to 1 line.
    assert tool_contents[0].startswith("[folded tool=read_file path=legacy.py range=1-60")
    assert "sha=" in tool_contents[0]
    assert "\n" not in tool_contents[0]
    assert tool_contents[1].startswith("[folded tool=run_command")
    assert "status=error" in tool_contents[1]
    # Turn 3 (latest error) and Turn 4 (latest test) must be preserved in full!
    assert tool_contents[2] == latest_error
    assert tool_contents[3] == latest_test
    # Turns 5 and 6 (last 2 units) must be preserved in full!
    assert tool_contents[4] == recent_read_1
    assert tool_contents[5] == recent_read_2

    assert metrics.folded_count == 2
    assert metrics.summarized_turns == 0
    assert metrics.saved_tokens > 0


def test_optimized_summarizes_evicted_units_under_tight_budget() -> None:
    turns = [
        _make_turn(
            i,
            [("read_file", {"path": f"src/mod_{i}.py"}, f"module {i}\n" + ("code = 1\n" * 120))],
        )
        for i in range(1, 9)
    ]
    history = _make_conversation(turns)
    memory = WorkingMemory(modified_files=["src/mod_5.py"], key_symbols=["run_task"])

    strategy = OptimizedContextStrategy(keep_recent_units=2)
    budget = 650
    built, metrics = strategy.build(history, memory, token_budget=budget)

    assert validate_atomic_pairing(built) is True
    assert metrics.sent_tokens <= budget
    assert metrics.summarized_turns > 0
    assert metrics.saved_tokens > 0
    assert any(
        m["role"] == "system" and "[Progress Summary:" in m["content"] for m in built
    )


def test_optimized_saves_significant_tokens_compared_to_baseline() -> None:
    noisy_turns = [
        _make_turn(
            i,
            [
                (
                    "read_file",
                    {"path": f"pkg/noise_{i}.py"},
                    f"# noise file {i}\n" + (f"def noise_fn_{i}(x):\n    return x + {i}\n" * 90),
                )
            ],
        )
        for i in range(1, 7)
    ]
    history = _make_conversation(noisy_turns)
    memory = WorkingMemory(key_symbols=["target_fn"])

    baseline = BaselineContextStrategy()
    optimized = OptimizedContextStrategy(keep_recent_units=2)

    # With a 6000-token budget, baseline keeps turns raw while optimized folds turns 1..4.
    base_msgs, base_metrics = baseline.build(history, memory, token_budget=6000)
    opt_msgs, opt_metrics = optimized.build(history, memory, token_budget=6000)

    assert validate_atomic_pairing(base_msgs) is True
    assert validate_atomic_pairing(opt_msgs) is True
    assert opt_metrics.folded_count == 4
    assert base_metrics.folded_count == 0
    assert opt_metrics.sent_tokens < base_metrics.sent_tokens * 0.6
    assert opt_metrics.saved_tokens > base_metrics.saved_tokens


def test_optimized_trims_single_oversized_newest_unit_and_handles_empty_history() -> None:
    strategy = OptimizedContextStrategy(keep_recent_units=2)

    empty_msgs, empty_metrics = strategy.build([], WorkingMemory(), token_budget=500)
    assert empty_msgs == []
    assert empty_metrics.raw_tokens == 0
    assert empty_metrics.sent_tokens == 0

    huge_output = "HEADER_KEEP\n" + ("payload line 1234567890\n" * 400) + "FOOTER_KEEP"
    history = _make_conversation(
        [_make_turn(1, [("read_file", {"path": "huge.py"}, huge_output)])]
    )
    built, metrics = strategy.build(history, WorkingMemory(), token_budget=450)
    assert validate_atomic_pairing(built) is True
    assert metrics.sent_tokens <= 450
    tool_msgs = [m for m in built if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert "HEADER_KEEP" in tool_msgs[0]["content"]
    assert "FOOTER_KEEP" in tool_msgs[0]["content"]

