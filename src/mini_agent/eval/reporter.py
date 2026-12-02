"""Markdown and standalone offline HTML reports for A/B evaluations.

The HTML report is one self-contained file: inline CSS, inline SVG/CSS bars and
inline JavaScript.  No CDN, font, image or script is fetched from the network,
so the report opens identically on an air-gapped machine and can be attached to
a pull request.  Both formats label mock runs as ``Offline Deterministic
Simulation`` and live runs as ``Live LLM``; they must never be confused.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mini_agent.eval.mock_solver import OFFLINE_SIMULATION_DETAIL, OFFLINE_SIMULATION_NOTE
from mini_agent.eval.tasks import CATEGORY_ORDER
from mini_agent.schemas import EvalComparison

DEFAULT_TITLE = "B1 Agent Evaluation Comparison"


@dataclass(frozen=True)
class ReportPaths:
    """Absolute paths of the generated pair of reports."""

    markdown_path: Path
    html_path: Path


class EvalReporter:
    """Render an :class:`EvalComparison` as Markdown plus one offline HTML file."""

    def __init__(
        self,
        output_dir: Path | str = Path("reports"),
        *,
        title: str = DEFAULT_TITLE,
        timestamp: datetime | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.title = title
        self.timestamp = timestamp or datetime.now(UTC)

    def generate(self, comparison: EvalComparison) -> ReportPaths:
        """Write both reports and attach their paths to the candidate run."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        suffix = self.timestamp.strftime("%Y%m%d_%H%M%S")
        short_id = comparison.candidate.eval_run.eval_run_id[:8]
        markdown_path = self.output_dir / f"eval_compare_{suffix}_{short_id}.md"
        html_path = self.output_dir / f"eval_compare_{suffix}_{short_id}.html"
        markdown_path.write_text(self._markdown(comparison), encoding="utf-8", newline="\n")
        html_path.write_text(self._html(comparison), encoding="utf-8", newline="\n")
        comparison.candidate.eval_run.report_md_path = markdown_path.resolve()
        comparison.candidate.eval_run.report_html_path = html_path.resolve()
        return ReportPaths(markdown_path=markdown_path, html_path=html_path)

    # -- shared data -------------------------------------------------------

    def _mode_label(self, comparison: EvalComparison) -> str:
        return (
            OFFLINE_SIMULATION_NOTE
            if comparison.candidate.eval_run.mode == "mock"
            else "Live LLM"
        )

    def _mode_detail(self, comparison: EvalComparison) -> str:
        if comparison.candidate.eval_run.mode == "mock":
            return OFFLINE_SIMULATION_DETAIL
        return (
            "Results were produced by a live OpenAI-compatible model. Token counts and "
            "estimated USD costs come from the provider usage reported for each run."
        )

    def _metrics(self, comparison: EvalComparison) -> list[tuple[str, str, str, str, float]]:
        baseline = comparison.baseline.eval_run
        candidate = comparison.candidate.eval_run
        pass_delta = (candidate.pass_rate - baseline.pass_rate) * 100.0
        token_delta = _percent_delta(baseline.avg_tokens, candidate.avg_tokens)
        latency_delta = _percent_delta(baseline.avg_latency_ms, candidate.avg_latency_ms)
        p95_delta = _percent_delta(baseline.p95_latency_ms, candidate.p95_latency_ms)
        cost_delta = _percent_delta(baseline.avg_cost_usd, candidate.avg_cost_usd)
        return [
            (
                "Pass@1",
                f"{baseline.pass_rate * 100:.1f}% ({baseline.passed_count}/{baseline.task_count})",
                f"{candidate.pass_rate * 100:.1f}% "
                f"({candidate.passed_count}/{candidate.task_count})",
                f"{_signed(pass_delta)} pp",
                pass_delta,
            ),
            (
                "Avg tokens",
                _format_number(baseline.avg_tokens),
                _format_number(candidate.avg_tokens),
                _signed_percent(token_delta),
                _favourable(token_delta),
            ),
            (
                "Avg latency",
                f"{baseline.avg_latency_ms:.1f} ms",
                f"{candidate.avg_latency_ms:.1f} ms",
                _signed_percent(latency_delta),
                _favourable(latency_delta),
            ),
            (
                "P95 latency",
                f"{baseline.p95_latency_ms:.1f} ms",
                f"{candidate.p95_latency_ms:.1f} ms",
                _signed_percent(p95_delta),
                _favourable(p95_delta),
            ),
            (
                "Avg cost",
                f"${baseline.avg_cost_usd:.6f}",
                f"${candidate.avg_cost_usd:.6f}",
                _signed_percent(cost_delta),
                _favourable(cost_delta),
            ),
        ]

    def _category_rows(self, comparison: EvalComparison) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for category in CATEGORY_ORDER:
            baseline = [
                result
                for result in comparison.baseline.results
                if result.category == category
            ]
            candidate = [
                result
                for result in comparison.candidate.results
                if result.category == category
            ]
            baseline_passed = sum(1 for result in baseline if result.passed)
            candidate_passed = sum(1 for result in candidate if result.passed)
            baseline_rate = baseline_passed / len(baseline) if baseline else 0.0
            candidate_rate = candidate_passed / len(candidate) if candidate else 0.0
            rows.append(
                {
                    "category": category,
                    "baseline_passed": baseline_passed,
                    "baseline_total": len(baseline),
                    "candidate_passed": candidate_passed,
                    "candidate_total": len(candidate),
                    "baseline_rate": baseline_rate,
                    "candidate_rate": candidate_rate,
                    "delta": candidate_rate - baseline_rate,
                }
            )
        return rows

    def _task_rows(self, comparison: EvalComparison) -> list[dict[str, Any]]:
        baseline = {result.task_id: result for result in comparison.baseline.results}
        candidate = {result.task_id: result for result in comparison.candidate.results}
        rows: list[dict[str, Any]] = []
        for task_id in sorted(set(baseline) | set(candidate)):
            base_result = baseline.get(task_id)
            candidate_result = candidate.get(task_id)
            reference = candidate_result or base_result
            assert reference is not None
            rows.append(
                {
                    "task_id": task_id,
                    "category": reference.category,
                    "difficulty": reference.difficulty,
                    "baseline": base_result,
                    "candidate": candidate_result,
                }
            )
        return rows

    # -- Markdown ----------------------------------------------------------

    def _markdown(self, comparison: EvalComparison) -> str:
        baseline = comparison.baseline.eval_run
        candidate = comparison.candidate.eval_run
        mode = self._mode_label(comparison)
        lines = [
            f"# {self.title}",
            "",
            f"**Mode:** {mode}",
            f"**Generated:** {self.timestamp.isoformat()}",
            f"**Baseline:** `{baseline.eval_run_id}` (`{baseline.strategy}`)",
            f"**Optimized:** `{candidate.eval_run_id}` (`{candidate.strategy}`)",
            "",
            f"> {self._mode_detail(comparison)}",
            "",
            "## Headline metrics",
            "",
            "| Metric | Baseline | Optimized | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, base_value, candidate_value, delta_text, _numeric in self._metrics(comparison):
            lines.append(f"| {name} | {base_value} | {candidate_value} | {delta_text} |")
        lines.extend(
            [
                "",
                "## Pass@1 by category",
                "",
                "| Category | Baseline | Optimized | Delta |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for row in self._category_rows(comparison):
            delta = row["delta"] * 100.0
            base_rate = _rate_text(row["baseline_passed"], row["baseline_total"])
            candidate_rate = _rate_text(row["candidate_passed"], row["candidate_total"])
            lines.append(
                f"| {row['category']} | {base_rate} | {candidate_rate} "
                f"| {_signed(delta)} pp |"
            )
        lines.extend(
            [
                "",
                "## Per-task detail",
                "",
                "| Task | Category | Difficulty | Baseline | Optimized "
                "| Tokens B→O | Latency B→O |",
                "| --- | --- | --- | --- | --- | ---: | ---: |",
            ]
        )
        for row in self._task_rows(comparison):
            base_result = row["baseline"]
            candidate_result = row["candidate"]
            base_state = _markdown_state(base_result)
            candidate_state = _markdown_state(candidate_result)
            token_text = (
                f"{_format_number(base_result.total_tokens)} → "
                f"{_format_number(candidate_result.total_tokens)}"
                if base_result and candidate_result
                else "-"
            )
            latency_text = (
                f"{base_result.duration_ms:.0f} → {candidate_result.duration_ms:.0f} ms"
                if base_result and candidate_result
                else "-"
            )
            lines.append(
                f"| {row['task_id']} | {row['category']} | {row['difficulty']} "
                f"| {base_state} | {candidate_state} | {token_text} | {latency_text} |"
            )
        lines.extend(
            [
                "",
                "## Notes",
                "",
                f"- Mode: **{mode}**.",
                "- Every task ran in a fresh temporary workspace; hidden tests were copied "
                "in only after the agent stopped.",
                "- Pass@1 is the fraction of tasks whose hidden tests all passed on the first "
                "evaluation attempt.",
                "",
            ]
        )
        return "\n".join(lines)

    # -- HTML --------------------------------------------------------------

    def _html(self, comparison: EvalComparison) -> str:
        baseline = comparison.baseline.eval_run
        candidate = comparison.candidate.eval_run
        mode = self._mode_label(comparison)
        escaped_title = html.escape(self.title)
        metrics = self._metrics(comparison)
        cards = "\n".join(
            _metric_card(name, base_value, candidate_value, delta_text, favourable)
            for name, base_value, candidate_value, delta_text, favourable in metrics
        )
        category_rows = self._category_rows(comparison)
        category_bars = "\n".join(_category_bar(row) for row in category_rows)
        token_bars = "\n".join(_resource_bar(row) for row in self._resource_rows(comparison))
        task_rows = self._task_rows(comparison)
        table_rows = "\n".join(_task_table_row(row) for row in task_rows)
        categories = "".join(
            f'<option value="{html.escape(row["category"])}">{html.escape(row["category"])}'
            "</option>"
            for row in category_rows
        )
        mode_class = "mode-offline" if candidate.mode == "mock" else "mode-live"
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: #0d1117; --panel: #161b22; --border: #30363d; --text: #e6edf3;
  --muted: #8b949e; --accent: #58a6ff; --good: #3fb950; --bad: #f85149;
  --warn: #d29922;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 32px; font: 15px/1.55 "Segoe UI", system-ui, sans-serif;
  background: var(--bg); color: var(--text); }}
h1, h2 {{ margin: 0 0 12px; line-height: 1.25; }}
h1 {{ font-size: 30px; }}
h2 {{ font-size: 20px; margin-top: 36px; }}
a {{ color: var(--accent); }}
.hero {{ border: 1px solid var(--border); border-radius: 14px; padding: 24px;
  background: linear-gradient(135deg, #161b22 0%, #111827 100%); }}
.mode {{ display: inline-block; margin: 6px 0 12px; padding: 4px 10px;
  border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: .04em;
  text-transform: uppercase; }}
.mode-offline {{ background: #1f2a37; color: #79c0ff; border: 1px solid #1f6feb; }}
.mode-live {{ background: #2d1f1f; color: #ffa198; border: 1px solid #cf222e; }}
.muted {{ color: var(--muted); }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 14px; margin-top: 20px; }}
.card {{ border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  background: var(--panel); }}
.card .name {{ color: var(--muted); font-size: 12px; text-transform: uppercase;
  letter-spacing: .05em; }}
.card .value {{ font-size: 22px; font-weight: 700; margin-top: 6px; }}
.card .base {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
.delta {{ margin-top: 10px; font-weight: 700; }}
.delta.good {{ color: var(--good); }}
.delta.bad {{ color: var(--bad); }}
.delta.neutral {{ color: var(--muted); }}
table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }}
th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }}
th {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
tr.pass td.state {{ color: var(--good); font-weight: 600; }}
tr.fail td.state {{ color: var(--bad); font-weight: 600; }}
.bar-row {{ display: grid; grid-template-columns: 150px 1fr 110px 1fr 90px;
  align-items: center; gap: 10px; margin: 7px 0; }}
.bar-label {{ color: var(--muted); font-size: 13px; text-align: right; }}
.bar-track {{ height: 18px; border-radius: 6px; background: #21262d; overflow: hidden;
  border: 1px solid var(--border); }}
.bar-fill {{ height: 100%; border-radius: 5px; }}
.bar-base {{ background: #8b949e; }}
.bar-cand {{ background: linear-gradient(90deg, #1f6feb, #58a6ff); }}
.bar-value {{ font-size: 12px; color: var(--muted); }}
.toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 12px; }}
input, select {{ background: var(--panel); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 12px; font: inherit; }}
input {{ min-width: 260px; }}
.status {{ color: var(--muted); font-size: 13px; }}
footer {{ margin-top: 44px; color: var(--muted); font-size: 12px; }}
</style>
</head>
<body>
<header class="hero">
  <h1>{escaped_title}</h1>
  <div class="mode {mode_class}">Mode: {html.escape(mode)}</div>
  <p class="muted">{html.escape(self._mode_detail(comparison))}</p>
  <p class="muted">Baseline <code>{html.escape(baseline.eval_run_id)}</code>
    versus candidate <code>{html.escape(candidate.eval_run_id)}</code>,
    generated {html.escape(self.timestamp.isoformat())}.</p>
  <section class="grid">
{cards}
  </section>
</header>

<h2>Pass@1 by category</h2>
<p class="muted">Each row shows baseline (grey) against optimized (blue); wider is better.</p>
<div>
{category_bars}
</div>

<h2>Resource comparison</h2>
<p class="muted">Lower is better for tokens, latency and cost; bars are normalised per metric.</p>
<div>
{token_bars}
</div>

<h2>Per-task detail</h2>
<div class="toolbar">
  <input id="task-filter" type="search" placeholder="Filter by task id, category or difficulty">
  <select id="category-filter">
    <option value="">All categories</option>
    {categories}
  </select>
  <span class="status" id="row-status"></span>
</div>
<table>
<thead><tr><th>Task</th><th>Category</th><th>Difficulty</th><th>Baseline</th>
<th>Optimized</th><th class="num">Baseline tokens</th><th class="num">Optimized tokens</th>
<th class="num">Baseline ms</th><th class="num">Optimized ms</th></tr></thead>
<tbody id="task-rows">
{table_rows}
</tbody>
</table>
<footer>Generated by mini_agent.eval.reporter. This file is fully self-contained and
works offline; no CDN assets are referenced.</footer>
<script>
(function () {{
  var filter = document.getElementById('task-filter');
  var category = document.getElementById('category-filter');
  var rows = Array.prototype.slice.call(document.querySelectorAll('#task-rows tr'));
  var status = document.getElementById('row-status');
  function apply() {{
    var text = filter.value.trim().toLowerCase();
    var selected = category.value;
    var visible = 0;
    rows.forEach(function (row) {{
      var matchesText = !text || row.getAttribute('data-search').indexOf(text) !== -1;
      var matchesCategory = !selected || row.getAttribute('data-category') === selected;
      var show = matchesText && matchesCategory;
      row.style.display = show ? '' : 'none';
      if (show) {{ visible += 1; }}
    }});
    status.textContent = 'Showing ' + visible + ' of ' + rows.length + ' tasks';
  }}
  filter.addEventListener('input', apply);
  category.addEventListener('change', apply);
  apply();
}})();
</script>
</body>
</html>
"""

    def _resource_rows(self, comparison: EvalComparison) -> list[dict[str, Any]]:
        baseline = comparison.baseline.eval_run
        candidate = comparison.candidate.eval_run
        return [
            {
                "label": "Avg tokens",
                "baseline": baseline.avg_tokens,
                "candidate": candidate.avg_tokens,
                "format": _format_number,
            },
            {
                "label": "Avg latency (ms)",
                "baseline": baseline.avg_latency_ms,
                "candidate": candidate.avg_latency_ms,
                "format": lambda value: f"{value:.1f}",
            },
            {
                "label": "P95 latency (ms)",
                "baseline": baseline.p95_latency_ms,
                "candidate": candidate.p95_latency_ms,
                "format": lambda value: f"{value:.1f}",
            },
            {
                "label": "Avg cost (USD)",
                "baseline": baseline.avg_cost_usd,
                "candidate": candidate.avg_cost_usd,
                "format": lambda value: f"${value:.6f}",
            },
        ]


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------


def _metric_card(
    name: str, base_value: str, candidate_value: str, delta_text: str, favourable: float
) -> str:
    tone = "neutral" if abs(favourable) < 1e-12 else ("good" if favourable > 0 else "bad")
    return f"""    <div class="card">
      <div class="name">{html.escape(name)}</div>
      <div class="value">{html.escape(candidate_value)}</div>
      <div class="base">baseline {html.escape(base_value)}</div>
      <div class="delta {tone}">{html.escape(delta_text)}</div>
    </div>"""


def _category_bar(row: dict[str, Any]) -> str:
    baseline_width = row["baseline_rate"] * 100.0
    candidate_width = row["candidate_rate"] * 100.0
    delta = row["delta"] * 100.0
    return (
        f'<div class="bar-row"><div class="bar-label">{html.escape(row["category"])}</div>'
        f'<div class="bar-track"><div class="bar-fill bar-base" '
        f'style="width:{baseline_width:.1f}%"></div></div>'
        f'<div class="bar-value">{_rate_text(row["baseline_passed"], row["baseline_total"])}</div>'
        f'<div class="bar-track"><div class="bar-fill bar-cand" '
        f'style="width:{candidate_width:.1f}%"></div></div>'
        f'<div class="bar-value">{_rate_text(row["candidate_passed"], row["candidate_total"])} '
        f"({_signed(delta)} pp)</div></div>"
    )


def _resource_bar(row: dict[str, Any]) -> str:
    baseline_value = float(row["baseline"])
    candidate_value = float(row["candidate"])
    peak = max(baseline_value, candidate_value, 1e-12)
    baseline_width = baseline_value / peak * 100.0
    candidate_width = candidate_value / peak * 100.0
    formatter = row["format"]
    return (
        f'<div class="bar-row"><div class="bar-label">{html.escape(row["label"])}</div>'
        f'<div class="bar-track"><div class="bar-fill bar-base" '
        f'style="width:{baseline_width:.1f}%"></div></div>'
        f'<div class="bar-value">{html.escape(formatter(baseline_value))}</div>'
        f'<div class="bar-track"><div class="bar-fill bar-cand" '
        f'style="width:{candidate_width:.1f}%"></div></div>'
        f'<div class="bar-value">{html.escape(formatter(candidate_value))}</div></div>'
    )


def _task_table_row(row: dict[str, Any]) -> str:
    base_result = row["baseline"]
    candidate_result = row["candidate"]
    state = "pass" if (candidate_result and candidate_result.passed) else "fail"
    search_text = f"{row['task_id']} {row['category']} {row['difficulty']}".lower()
    return (
        f'<tr class="{state}" data-category="{html.escape(row["category"])}" '
        f'data-search="{html.escape(search_text, quote=True)}">'
        f'<td>{html.escape(row["task_id"])}</td>'
        f'<td>{html.escape(row["category"])}</td>'
        f'<td>{html.escape(row["difficulty"])}</td>'
        f'<td class="state">{_task_state(base_result)}</td>'
        f'<td class="state">{_task_state(candidate_result)}</td>'
        f'<td class="num">{_task_number(base_result, "total_tokens")}</td>'
        f'<td class="num">{_task_number(candidate_result, "total_tokens")}</td>'
        f'<td class="num">{_task_number(base_result, "duration_ms", digits=0)}</td>'
        f'<td class="num">{_task_number(candidate_result, "duration_ms", digits=0)}</td>'
        f"</tr>"
    )


def _task_state(result: Any) -> str:
    if result is None:
        return "missing"
    return "pass" if result.passed else "fail"


def _task_number(result: Any, attribute: str, digits: int = 0) -> str:
    if result is None:
        return "-"
    value = getattr(result, attribute)
    return f"{value:,.{digits}f}"


# ---------------------------------------------------------------------------
# number helpers
# ---------------------------------------------------------------------------


def _rate_text(passed: int, total: int) -> str:
    if total == 0:
        return "n/a"
    return f"{passed / total * 100:.1f}% ({passed}/{total})"


def _markdown_state(result: Any) -> str:
    if result is None:
        return "-"
    if result.passed:
        return f"PASS ({result.tests_passed}/{result.tests_total})"
    return f"FAIL ({result.tests_passed}/{result.tests_total})"


def _format_number(value: float) -> str:
    if value >= 1000:
        return f"{value:,.0f}"
    return f"{value:,.1f}"


def _signed(value: float) -> str:
    if abs(value) < 0.05:
        return "0.0"
    return f"{value:+.1f}"


def _signed_percent(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) < 0.05:
        return "0.0%"
    return f"{value:+.1f}%"


def _percent_delta(baseline: float, candidate: float) -> float | None:
    if baseline == 0:
        return None
    return (candidate - baseline) / baseline * 100.0


def _favourable(delta: float | None) -> float:
    """Return a positive value when a lower resource metric improved."""
    if delta is None:
        return 0.0
    return -delta


__all__ = ["DEFAULT_TITLE", "EvalReporter", "ReportPaths"]
