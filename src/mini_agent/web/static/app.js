/**
 * mini-agent B1 Web Console SPA entry module.
 * Zero CDN dependencies, zero inline scripts, strict DOM textContent (XSS-safe).
 */

import {
  renderEvalCategoryMetricChart,
  renderEvalCategoryPassChart,
  renderTurnTokensChart,
  renderWaterfallChart,
} from "/static/charts.js";
import { renderDiffView } from "/static/diff_view.js";

const state = {
  publicDemo: false,
  activeTab: "runs",
  activeSubtab: "steps",
  runs: [],
  selectedRunId: null,
  selectedRunDetail: null,
  selectedDiffPath: null,
  overview: null,
  traceRunId: null,
  traceRunDetail: null,
  toolScope: "global",
  evals: [],
  evalComparison: null,
  evalMetric: "tokens",
  eventSource: null,
  liveEvents: [],
  activeEvalJobTimer: null,
};

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined) continue;
    if (k === "className") node.className = v;
    else if (k === "textContent") node.textContent = String(v);
    else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) node.dataset[dk] = String(dv);
    } else {
      node.setAttribute(k, String(v));
    }
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

function showToast(message, tone = "info") {
  const container = $("toast-container");
  const toast = el("div", { className: `toast toast-${tone}`, textContent: message });
  container.appendChild(toast);
  setTimeout(() => {
    toast.remove();
  }, 4200);
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const contentType = res.headers.get("content-type") || "";
  const data = contentType.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail =
      typeof data === "object" && data !== null && data.detail
        ? String(data.detail)
        : `HTTP ${res.status}`;
    throw new Error(detail);
  }
  return data;
}

function fmtNum(val) {
  return Number(val || 0).toLocaleString();
}

function fmtMs(val) {
  const n = Number(val || 0);
  if (n >= 1000) return `${(n / 1000).toFixed(2)}s`;
  return `${Math.round(n)}ms`;
}

function fmtUsd(val) {
  const n = Number(val || 0);
  return `$${n.toFixed(n > 0 && n < 0.01 ? 5 : 4)}`;
}

function fmtPct(rate) {
  return `${(Number(rate || 0) * 100).toFixed(1)}%`;
}

function statusBadgeClass(status) {
  if (status === "completed") return "badge-ok";
  if (status === "running") return "badge-info";
  if (status === "budget_exceeded" || status === "cancelled") return "badge-warn";
  return "badge-err";
}

function stepBadgeClass(stepType) {
  if (stepType === "llm_call") return "badge-llm";
  if (stepType === "mcp_call") return "badge-mcp";
  if (stepType === "tool_call") return "badge-ok";
  if (stepType === "context_compact") return "badge-warn";
  return "badge-info";
}

function strategyBadgeClass(strategy) {
  return strategy === "optimized" ? "badge-info" : "badge-subtle";
}

/* ==================== THEME & NAVIGATION ==================== */

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("mini_agent_theme", theme);
  $("btn-theme-toggle").textContent = theme === "dark" ? "浅色主题" : "深色主题";
  // Re-render charts so theme CSS variables update inside SVG/Canvas
  if (state.traceRunDetail) renderTraceCharts();
  if (state.evalComparison) renderEvalCharts();
}

function initTheme() {
  const saved = localStorage.getItem("mini_agent_theme") || "dark";
  applyTheme(saved === "light" ? "light" : "dark");
  $("btn-theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const isTarget = btn.dataset.tab === tabName;
    btn.classList.toggle("active", isTarget);
    btn.setAttribute("aria-selected", String(isTarget));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tabName}`);
  });

  if (tabName === "trace") {
    loadTraceTab();
  } else if (tabName === "eval") {
    loadEvalTab();
  }
}

function switchSubtab(subtabName) {
  state.activeSubtab = subtabName;
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.subtab === subtabName);
  });
  document.querySelectorAll(".subpanel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `subpanel-${subtabName}`);
  });
}

/* ==================== HEALTH ==================== */

async function loadHealth() {
  const dot = $("health-dot");
  const text = $("health-text");
  try {
    const info = await apiFetch("/api/health");
    state.publicDemo = Boolean(info.public_demo_mode);
    $("public-demo-banner").classList.toggle("hidden", !state.publicDemo);
    $("input-workspace").readOnly = state.publicDemo;
    $("select-mode").querySelector('[value="live"]').disabled = state.publicDemo;
    $("input-model").disabled = state.publicDemo;
    if (state.publicDemo) {
      $("input-workspace").value = ".";
      $("select-mode").value = "mock";
      $("input-task").placeholder = "例如：修复示例加法函数";
    }
    $("app-version").textContent = `v${info.version}`;
    dot.className = "dot dot-ok";
    text.textContent = `${info.store_backend} · ${info.has_api_key ? "API Ready" : "Offline Mock"}`;
  } catch (err) {
    dot.className = "dot dot-err";
    text.textContent = `Offline (${err.message})`;
  }
}

/* ==================== TAB 1: RUNS & LIVE ==================== */

async function loadRunsList() {
  const params = new URLSearchParams({ limit: "100" });
  const strategy = $("filter-runs-strategy").value;
  const status = $("filter-runs-status").value;
  const q = $("filter-runs-search").value.trim();
  if (strategy) params.set("strategy", strategy);
  if (status) params.set("status", status);
  if (q) params.set("q", q);

  try {
    const data = await apiFetch(`/api/runs?${params.toString()}`);
    state.runs = data.runs || [];
    renderRunsList();
    populateTraceRunSelector();

    if (!state.selectedRunId && state.runs.length > 0) {
      await selectRun(state.runs[0].run_id);
    }
  } catch (err) {
    showToast(`加载运行列表失败: ${err.message}`, "err");
  }
}

function renderRunsList() {
  const listEl = $("runs-list");
  listEl.replaceChildren();
  $("runs-count").textContent = `${state.runs.length} 条`;

  if (state.runs.length === 0) {
    listEl.appendChild(
      el("div", { className: "muted-text", style: "padding: 16px; text-align: center;" }, "暂无匹配的运行记录")
    );
    return;
  }

  for (const run of state.runs) {
    const isActive = run.run_id === state.selectedRunId;
    const item = el(
      "button",
      {
        type: "button",
        className: `run-item${isActive ? " active" : ""}`,
        onClick: () => selectRun(run.run_id),
      },
      el(
        "div",
        { className: "run-item-top" },
        el("span", { className: `badge ${statusBadgeClass(run.status)}`, textContent: run.status }),
        el("span", { className: `badge ${strategyBadgeClass(run.strategy)}`, textContent: run.strategy }),
        run.eval_task_id
          ? el("span", { className: "badge badge-subtle mono", textContent: run.eval_task_id })
          : null
      ),
      el("div", { className: "run-item-task", title: run.task, textContent: run.task }),
      el(
        "div",
        { className: "run-item-stats" },
        el("span", { textContent: `${run.total_turns} turns · ${fmtNum(run.total_tokens)} tok` }),
        el("span", { textContent: fmtMs(run.duration_ms) })
      )
    );
    listEl.appendChild(item);
  }
}

async function selectRun(runId, opts = {}) {
  state.selectedRunId = runId;
  state.selectedDiffPath = null;
  renderRunsList();

  try {
    const detail = await apiFetch(`/api/runs/${encodeURIComponent(runId)}`);
    state.selectedRunDetail = detail;
    renderRunDetail();
    if (opts.openDiff) {
      switchSubtab("diff");
    }
    if (detail.run.status === "running" && !opts.skipStream) {
      attachEventStream(runId);
    }
  } catch (err) {
    showToast(`加载运行详情失败: ${err.message}`, "err");
  }
}

function renderRunDetail() {
  const detail = state.selectedRunDetail;
  if (!detail) {
    $("run-empty-state").classList.remove("hidden");
    $("run-detail-container").classList.add("hidden");
    return;
  }

  $("run-empty-state").classList.add("hidden");
  $("run-detail-container").classList.remove("hidden");

  const { run, steps = [], diffs = [], metrics = {} } = detail;

  const badges = $("run-header-badges");
  badges.replaceChildren(
    el("span", { className: `badge ${statusBadgeClass(run.status)}`, textContent: run.status }),
    el("span", { className: `badge ${strategyBadgeClass(run.strategy)}`, textContent: `strategy: ${run.strategy}` }),
    el("span", { className: "badge badge-subtle", textContent: `model: ${run.model}` }),
    el("span", { className: "badge badge-subtle", textContent: `sandbox: ${run.sandbox_mode}` }),
    run.eval_task_id
      ? el("span", { className: "badge badge-mcp", textContent: `eval: ${run.eval_task_id}` })
      : null
  );

  $("run-header-task").textContent = run.task;
  $("run-header-meta").textContent = `Run ID: ${run.run_id}  |  Workspace: ${run.workspace}`;

  const strip = $("run-metrics-strip");
  strip.replaceChildren(
    buildMiniMetric("轮次 (Turns)", String(run.total_turns)),
    buildMiniMetric("总 Token", `${fmtNum(run.total_tokens)} (${fmtNum(run.prompt_tokens)}/${fmtNum(run.completion_tokens)})`),
    buildMiniMetric("总耗时", fmtMs(run.duration_ms)),
    buildMiniMetric("预估费用", fmtUsd(run.estimated_cost_usd)),
    buildMiniMetric(
      "上下文压缩节省",
      metrics.context_saved_tokens > 0
        ? `${fmtNum(metrics.context_saved_tokens)} tok (${metrics.context_savings_pct}%)`
        : "0 tok"
    )
  );

  $("steps-badge-count").textContent = String(steps.length);
  $("diffs-badge-count").textContent = String(diffs.length);

  renderStepsTimeline(steps);

  const finalCard = $("final-answer-card");
  if (run.final_answer) {
    finalCard.classList.remove("hidden");
    $("final-answer-text").textContent = run.final_answer;
  } else {
    finalCard.classList.add("hidden");
  }

  renderCurrentDiffView();
}

function buildMiniMetric(label, value) {
  return el(
    "div",
    { className: "mini-metric" },
    el("div", { className: "mini-metric-label", textContent: label }),
    el("div", { className: "mini-metric-val", textContent: value })
  );
}

function renderStepsTimeline(steps) {
  const container = $("steps-timeline");
  container.replaceChildren();

  if (!steps || steps.length === 0) {
    container.appendChild(
      el("div", { className: "card empty-state", style: "padding: 28px;" },
        el("p", { className: "muted-text", textContent: "尚无记录的步骤（运行进行中时将随 SSE 事件自动刷新）。" })
      )
    );
    return;
  }

  for (const step of steps) {
    const card = el("div", {
      className: `step-card type-${step.step_type}${step.ok === false ? " is-error" : ""}`,
    });

    const headLeft = el(
      "div",
      { className: "step-head-left" },
      el("span", { className: "badge badge-subtle mono", textContent: `Turn ${step.turn}` }),
      el("span", { className: `badge ${stepBadgeClass(step.step_type)}`, textContent: step.step_type }),
      step.tool_name
        ? el("span", { className: "mono", style: "font-weight: 600;", textContent: step.tool_name })
        : null,
      step.tool_source
        ? el("span", {
            className: `badge ${step.tool_source.startsWith("mcp") ? "badge-mcp" : "badge-subtle"}`,
            textContent: step.tool_source,
          })
        : null,
      step.ok === false
        ? el("span", { className: "badge badge-err", textContent: "FAILED" })
        : null
    );

    const tokenCount = (step.prompt_tokens || 0) + (step.completion_tokens || 0);
    const headRight = el(
      "div",
      { className: "step-head-right" },
      tokenCount > 0 ? el("span", { textContent: `${fmtNum(tokenCount)} tok` }) : null,
      step.cost_usd > 0 ? el("span", { textContent: fmtUsd(step.cost_usd) }) : null,
      el("span", { textContent: fmtMs(step.latency_ms) })
    );

    card.appendChild(el("div", { className: "step-head" }, headLeft, headRight));

    if (step.thought) {
      card.appendChild(el("p", { className: "step-thought", textContent: step.thought }));
    }

    if (step.error_msg) {
      card.appendChild(
        el("div", { className: "code-block", style: "color: var(--rose);", textContent: `Error: ${step.error_msg}` })
      );
    }

    // Context compaction bar
    if (step.context_raw_tokens > 0 || step.context_saved_tokens > 0) {
      const raw = step.context_raw_tokens || 1;
      const saved = step.context_saved_tokens || 0;
      const pct = Math.min(100, Math.round((saved / raw) * 100));
      const fill = el("div", { className: "compact-bar-fill" });
      fill.style.width = `${pct}%`;

      card.appendChild(
        el(
          "div",
          { className: "compact-bar-wrap" },
          el("div", {
            textContent:
              `上下文压缩: ${fmtNum(step.context_raw_tokens)} → ${fmtNum(step.context_sent_tokens)} tokens ` +
              `(节省 ${fmtNum(saved)} / ${pct}%, 折叠 ${step.context_folded_count} 条观测, 摘要 ${step.context_summarized_turns} 轮)`,
          }),
          el("div", { className: "compact-bar-track" }, fill)
        )
      );
    }

    // Collapsible Arguments JSON
    if (step.arguments_json && Object.keys(step.arguments_json).length > 0) {
      const det = el("details", { className: "step-details" });
      det.appendChild(el("summary", { textContent: "查看入参 (Arguments JSON)" }));
      det.appendChild(
        el("pre", { className: "code-block", textContent: JSON.stringify(step.arguments_json, null, 2) })
      );
      card.appendChild(det);
    }

    // Collapsible Result
    const resultText = step.result_full || step.result_preview;
    if (resultText) {
      const det = el("details", { className: "step-details" });
      det.appendChild(el("summary", { textContent: "查看输出 (Result)" }));
      det.appendChild(el("pre", { className: "code-block", textContent: resultText }));
      card.appendChild(det);
    }

    container.appendChild(card);
  }
}

function renderCurrentDiffView() {
  const detail = state.selectedRunDetail;
  if (!detail) return;
  const root = $("diff-view-root");
  renderDiffView(root, detail.diffs || [], {
    rollbackAvailable: detail.rollback_available !== false,
    selectedPath: state.selectedDiffPath,
    onSelectFile: (filePath) => {
      state.selectedDiffPath = filePath;
      renderCurrentDiffView();
    },
    onRollbackAll: async () => {
      try {
        const res = await apiFetch(
          `/api/runs/${encodeURIComponent(detail.run.run_id)}/rollback`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({}),
          }
        );
        showToast(`整次运行回滚完成，已恢复 ${res.restored_count} 个文件`, "ok");
      } catch (err) {
        showToast(`回滚失败: ${err.message}`, "err");
      }
    },
    onRollbackFile: async (filePath) => {
      try {
        const res = await apiFetch(
          `/api/runs/${encodeURIComponent(detail.run.run_id)}/rollback`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ file_path: filePath }),
          }
        );
        showToast(`已回滚文件: ${res.rolled_back_files.join(", ") || filePath}`, "ok");
      } catch (err) {
        showToast(`文件回滚失败: ${err.message}`, "err");
      }
    },
  });
}

/* ==================== SSE LIVE STREAM ==================== */

function closeEventStream() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
}

function setSseIndicator(mode, label) {
  const dot = $("sse-dot");
  dot.className =
    mode === "live"
      ? "dot dot-live"
      : mode === "ok"
      ? "dot dot-ok"
      : mode === "err"
      ? "dot dot-err"
      : "dot dot-muted";
  $("sse-label").textContent = label;
}

function appendLiveEvent(evtObj) {
  state.liveEvents.push(evtObj);
  const card = $("live-stream-card");
  card.classList.remove("hidden");
  $("live-event-count").textContent = `${state.liveEvents.length} events`;

  const feed = $("live-events-feed");
  const p = evtObj.payload || {};
  let summary = "";
  if (evtObj.event_type === "tool_started" || evtObj.event_type === "tool_finished") {
    summary = `${p.tool_name || ""} (${p.tool_source || "builtin"})${p.latency_ms ? ` · ${p.latency_ms}ms` : ""}`;
  } else if (evtObj.event_type === "context_compacted") {
    summary = `saved ${fmtNum(p.saved_tokens)} tok (folded ${p.folded_count || 0})`;
  } else if (evtObj.event_type === "llm_responded") {
    summary = p.thought || p.result_preview || `${fmtNum(p.prompt_tokens)} in / ${fmtNum(p.completion_tokens)} out`;
  } else if (evtObj.event_type === "run_finished") {
    summary = `status=${p.status || "done"}, turns=${p.total_turns ?? "-"}, tokens=${fmtNum(p.total_tokens)}`;
  } else if (evtObj.event_type === "run_started") {
    summary = `${p.strategy || ""} · ${p.model || ""}`;
  } else {
    summary = JSON.stringify(p);
  }

  const row = el(
    "div",
    { className: "live-event-row" },
    el("span", { className: "badge badge-subtle", textContent: `T${evtObj.turn ?? 0}` }),
    el("span", { className: "badge badge-info", textContent: evtObj.event_type }),
    el("span", { textContent: summary })
  );
  feed.appendChild(row);
  feed.scrollTop = feed.scrollHeight;
}

function attachEventStream(runId) {
  closeEventStream();
  state.liveEvents = [];
  $("live-events-feed").replaceChildren();
  $("live-stream-card").classList.remove("hidden");
  setSseIndicator("live", "Streaming SSE...");

  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
  state.eventSource = es;

  const eventTypes = [
    "run_started",
    "turn_started",
    "context_compacted",
    "llm_responded",
    "tool_started",
    "tool_finished",
    "diff_updated",
    "run_finished",
  ];

  const handleEvent = (rawEvt) => {
    let parsed;
    try {
      parsed = JSON.parse(rawEvt.data);
    } catch {
      return;
    }
    appendLiveEvent(parsed);

    if (parsed.event_type === "run_finished") {
      closeEventStream();
      setSseIndicator("ok", "Completed");
      loadRunsList();
      selectRun(runId, { skipStream: true });
      showToast(`运行完成 (${parsed.payload?.status || "done"})`, "ok");
    } else if (
      parsed.event_type === "tool_finished" ||
      parsed.event_type === "llm_responded" ||
      parsed.event_type === "diff_updated"
    ) {
      apiFetch(`/api/runs/${encodeURIComponent(runId)}`)
        .then((detail) => {
          if (state.selectedRunId === runId) {
            state.selectedRunDetail = detail;
            renderRunDetail();
          }
        })
        .catch(() => {});
    }
  };

  for (const type of eventTypes) {
    es.addEventListener(type, handleEvent);
  }

  es.onerror = () => {
    if (state.eventSource === es) {
      closeEventStream();
      setSseIndicator("idle", "Stream closed");
      loadRunsList();
      selectRun(runId, { skipStream: true });
    }
  };
}

async function handleLaunchSubmit(evt) {
  evt.preventDefault();
  const btn = $("btn-launch-run");
  const payload = {
    task: $("input-task").value.trim(),
    workspace: $("input-workspace").value.trim() || ".",
    strategy: $("select-strategy").value,
    mode: $("select-mode").value,
  };
  const modelVal = $("input-model").value.trim();
  if (modelVal) payload.model = modelVal;

  if (!payload.task) {
    showToast("请输入任务指令", "warn");
    return;
  }

  btn.disabled = true;
  try {
    const created = await apiFetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    showToast(`任务已启动 (${created.run_id.slice(0, 8)})`, "info");
    switchSubtab("steps");
    state.selectedRunId = created.run_id;
    await loadRunsList();
    await selectRun(created.run_id, { skipStream: true });
    attachEventStream(created.run_id);
  } catch (err) {
    showToast(`启动失败: ${err.message}`, "err");
    setSseIndicator("err", "Launch failed");
  } finally {
    btn.disabled = false;
  }
}

function triggerJsonlDownload(runId) {
  if (!runId) return;
  const link = document.createElement("a");
  link.href = `/api/runs/${encodeURIComponent(runId)}/export`;
  link.download = `run_${runId}.jsonl`;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

/* ==================== TAB 2: TRACE MONITOR ==================== */

async function loadTraceTab() {
  try {
    state.overview = await apiFetch("/api/overview");
    renderTraceOverview();
    populateTraceRunSelector();

    const targetRunId = state.traceRunId || state.selectedRunId || state.runs[0]?.run_id;
    if (targetRunId) {
      await loadTraceRunDetail(targetRunId);
    } else {
      state.traceRunDetail = null;
      renderTraceCharts();
      renderToolStatsTable();
    }
  } catch (err) {
    showToast(`加载 Trace 监控数据失败: ${err.message}`, "err");
  }
}

function renderTraceOverview() {
  const ov = state.overview;
  if (!ov) return;

  const kpiGrid = $("trace-kpi-grid");
  kpiGrid.replaceChildren(
    buildKpiCard(
      "总运行数",
      fmtNum(ov.total_runs),
      `成功 ${ov.completed_runs} · 失败 ${ov.failed_runs} · 运行中 ${ov.running_runs}`
    ),
    buildKpiCard("总体成功率", fmtPct(ov.success_rate), `已完成 ${ov.terminal_runs} 次终态运行`),
    buildKpiCard(
      "平均 / P95 耗时",
      `${fmtMs(ov.avg_duration_ms)} / ${fmtMs(ov.p95_duration_ms)}`,
      `P50 延迟: ${fmtMs(ov.p50_duration_ms)}`
    ),
    buildKpiCard(
      "累计 Token / 费用",
      fmtNum(ov.total_tokens),
      `估算总费用 ${fmtUsd(ov.total_cost_usd)} · 缓存 ${fmtNum(ov.cached_tokens)}`
    ),
    buildKpiCard(
      "Optimized 节省率",
      ov.token_savings_pct !== null && ov.token_savings_pct !== undefined
        ? `${ov.token_savings_pct > 0 ? "-" : "+"}${Math.abs(ov.token_savings_pct).toFixed(1)}%`
        : "N/A",
      "对比 Baseline 平均 Token 消耗"
    ),
    buildKpiCard("Eval 评测批次", fmtNum(ov.eval_count), "SQLite / Store 历史汇总")
  );

  const stratStrip = $("trace-strategy-strip");
  stratStrip.replaceChildren();
  for (const name of ["baseline", "optimized"]) {
    const s = ov.strategies?.[name];
    if (!s) continue;
    stratStrip.appendChild(
      el(
        "div",
        { className: "strategy-card" },
        el(
          "div",
          { className: "panel-header", style: "margin-bottom: 0;" },
          el("span", { className: `badge ${strategyBadgeClass(name)}`, textContent: `strategy: ${name}` }),
          el("span", { className: "muted-text", textContent: `${s.run_count} runs` })
        ),
        el(
          "div",
          { className: "strategy-card-stats" },
          buildMiniMetric("成功率", fmtPct(s.success_rate)),
          buildMiniMetric("平均 Token", fmtNum(Math.round(s.avg_tokens))),
          buildMiniMetric("平均耗时", fmtMs(s.avg_duration_ms)),
          buildMiniMetric("P95 耗时", fmtMs(s.p95_duration_ms))
        )
      )
    );
  }
}

function buildKpiCard(label, value, subtitle, deltaBadge = null) {
  return el(
    "div",
    { className: "kpi-card" },
    el("div", { className: "kpi-label", textContent: label }),
    el("div", { className: "kpi-value", textContent: value }),
    el("div", { className: "kpi-sub" }, deltaBadge, el("span", { textContent: subtitle }))
  );
}

function populateTraceRunSelector() {
  const select = $("trace-run-select");
  const prev = state.traceRunId || select.value;
  select.replaceChildren();
  if (state.runs.length === 0) {
    select.appendChild(el("option", { value: "", textContent: "暂无运行记录" }));
    return;
  }
  for (const run of state.runs) {
    const label = `[${run.strategy}] ${run.eval_task_id ? `${run.eval_task_id} ` : ""}${run.task.slice(0, 48)} (${fmtNum(run.total_tokens)} tok)`;
    const opt = el("option", { value: run.run_id, textContent: label });
    if (run.run_id === prev) opt.selected = true;
    select.appendChild(opt);
  }
}

async function loadTraceRunDetail(runId) {
  state.traceRunId = runId;
  const select = $("trace-run-select");
  if (select && select.value !== runId) select.value = runId;
  try {
    state.traceRunDetail = await apiFetch(`/api/runs/${encodeURIComponent(runId)}`);
    renderTraceCharts();
    renderToolStatsTable();
  } catch (err) {
    showToast(`加载轨迹详情失败: ${err.message}`, "err");
  }
}

function renderTraceCharts() {
  const tooltip = $("chart-tooltip");
  const metrics = state.traceRunDetail?.metrics || {};
  renderWaterfallChart(
    $("waterfall-chart-container"),
    $("waterfall-legend"),
    metrics.waterfall || [],
    tooltip
  );
  renderTurnTokensChart(
    $("turn-tokens-chart-container"),
    $("tokens-legend"),
    metrics.turns || [],
    tooltip
  );
}

function renderToolStatsTable() {
  const tbody = $("tool-stats-tbody");
  tbody.replaceChildren();

  const rows =
    state.toolScope === "run"
      ? state.traceRunDetail?.metrics?.tool_stats || []
      : state.overview?.tool_stats || [];

  if (rows.length === 0) {
    tbody.appendChild(
      el(
        "tr",
        {},
        el("td", { colSpan: "7", className: "muted-text", style: "text-align: center; padding: 20px;", textContent: "暂无工具调用记录" })
      )
    );
    return;
  }

  for (const row of rows) {
    const pct = Math.round((row.success_rate || 0) * 100);
    const barFill = el("div", { className: "rate-bar-fill" });
    barFill.style.width = `${pct}%`;

    tbody.appendChild(
      el(
        "tr",
        {},
        el("td", { className: "mono", style: "font-weight: 600;", textContent: row.tool_name }),
        el(
          "td",
          {},
          el("span", {
            className: `badge ${row.tool_source.startsWith("mcp") ? "badge-mcp" : "badge-subtle"}`,
            textContent: row.tool_source,
          })
        ),
        el("td", { className: "num", textContent: fmtNum(row.calls) }),
        el("td", { className: "num", textContent: fmtNum(row.successes) }),
        el("td", { className: "num", textContent: fmtNum(row.failures) }),
        el(
          "td",
          {},
          el(
            "div",
            { className: "rate-bar-cell" },
            el("div", { className: "rate-bar-track" }, barFill),
            el("span", { textContent: `${pct}%` })
          )
        ),
        el("td", { className: "num", textContent: fmtMs(row.avg_latency_ms) })
      )
    );
  }
}

/* ==================== TAB 3: EVAL DASHBOARD ==================== */

async function loadEvalTab(preferIds = null) {
  try {
    const data = await apiFetch("/api/evals");
    state.evals = data.evals || [];
    populateEvalSelectors(preferIds);

    const baseId = $("eval-baseline-select").value;
    const optId = $("eval-optimized-select").value;
    if (baseId && optId) {
      await loadEvalComparison(baseId, optId);
    } else {
      state.evalComparison = null;
      $("eval-empty-state").classList.remove("hidden");
      $("eval-dashboard-content").classList.add("hidden");
    }
  } catch (err) {
    showToast(`加载 Eval 列表失败: ${err.message}`, "err");
  }
}

function populateEvalSelectors(preferIds = null) {
  const baseSel = $("eval-baseline-select");
  const optSel = $("eval-optimized-select");
  const prevBase = preferIds?.baselineId || baseSel.value;
  const prevOpt = preferIds?.optimizedId || optSel.value;

  baseSel.replaceChildren();
  optSel.replaceChildren();

  if (state.evals.length === 0) {
    baseSel.appendChild(el("option", { value: "", textContent: "无评测批次" }));
    optSel.appendChild(el("option", { value: "", textContent: "无评测批次" }));
    return;
  }

  for (const ev of state.evals) {
    const text = `[${ev.strategy}/${ev.mode}] ${ev.name} — Pass@1 ${fmtPct(ev.pass_rate)} (${ev.passed_count}/${ev.task_count})`;
    baseSel.appendChild(el("option", { value: ev.eval_run_id, textContent: text }));
    optSel.appendChild(el("option", { value: ev.eval_run_id, textContent: text }));
  }

  const preferred = state.publicDemo
    ? state.evals.filter((e) => e.mode === "live").sort((a, b) => b.task_count - a.task_count)
    : [];
  const defaultBase =
    state.evals.find((e) => e.eval_run_id === prevBase)?.eval_run_id ||
    preferred.find((e) => e.strategy === "baseline")?.eval_run_id ||
    state.evals.find((e) => e.strategy === "baseline")?.eval_run_id ||
    state.evals[0].eval_run_id;

  const defaultOpt =
    state.evals.find((e) => e.eval_run_id === prevOpt)?.eval_run_id ||
    preferred.find((e) => e.strategy === "optimized")?.eval_run_id ||
    state.evals.find((e) => e.strategy === "optimized")?.eval_run_id ||
    state.evals[0].eval_run_id;

  baseSel.value = defaultBase;
  optSel.value = defaultOpt;
}

async function loadEvalComparison(baselineId, optimizedId) {
  try {
    const url = `/api/evals/compare?baseline_id=${encodeURIComponent(baselineId)}&optimized_id=${encodeURIComponent(optimizedId)}`;
    state.evalComparison = await apiFetch(url);
    $("eval-empty-state").classList.add("hidden");
    $("eval-dashboard-content").classList.remove("hidden");
    renderEvalDashboard();
  } catch (err) {
    showToast(`加载对比报告失败: ${err.message}`, "err");
  }
}

function renderEvalDashboard() {
  const cmp = state.evalComparison;
  if (!cmp) return;

  const bRun = cmp.baseline.eval_run;
  const cRun = cmp.candidate.eval_run;
  const d = cmp.summary_deltas;

  const modeLabel = (mode) =>
    mode === "live" ? "Live LLM API" : "Offline Deterministic Simulation (Mock)";

  const banner = $("eval-mode-banner");
  banner.replaceChildren(
    el(
      "div",
      {},
      el("span", { className: `badge ${cRun.mode === "live" ? "badge-ok" : "badge-info"}`, textContent: `Mode: ${modeLabel(cRun.mode)}` }),
      el("span", { style: "margin-left: 8px;", textContent: `Baseline: ${bRun.name} (${bRun.model})  vs  Candidate: ${cRun.name} (${cRun.model})` })
    ),
    el("span", { className: "mono", textContent: `${cRun.task_count} tasks` })
  );

  const passBadge = el("span", {
    className: `badge ${d.pass_rate_delta_pp > 0 ? "badge-ok" : d.pass_rate_delta_pp < 0 ? "badge-err" : "badge-subtle"}`,
    textContent: `${d.pass_rate_delta_pp >= 0 ? "+" : ""}${d.pass_rate_delta_pp.toFixed(1)} pp (${d.passed_delta >= 0 ? "+" : ""}${d.passed_delta} 题)`,
  });

  const tokBadge = el("span", {
    className: `badge ${d.token_savings_pct > 0 ? "badge-ok" : d.token_savings_pct < 0 ? "badge-err" : "badge-subtle"}`,
    textContent: d.token_savings_pct >= 0
      ? `节省 ${d.token_savings_pct.toFixed(1)}%`
      : `增加 ${Math.abs(d.token_savings_pct).toFixed(1)}%`,
  });

  const p95Badge = el("span", {
    className: `badge ${d.p95_latency_delta_ms <= 0 ? "badge-ok" : "badge-warn"}`,
    textContent: `${d.p95_latency_delta_ms >= 0 ? "+" : ""}${Math.round(d.p95_latency_delta_ms)}ms`,
  });

  const costBadge = el("span", {
    className: `badge ${d.avg_cost_delta_usd <= 0 ? "badge-ok" : "badge-warn"}`,
    textContent: `${d.avg_cost_delta_usd >= 0 ? "+" : "-"}${fmtUsd(Math.abs(d.avg_cost_delta_usd))}/题`,
  });

  $("eval-delta-cards").replaceChildren(
    buildKpiCard(
      "Pass@1 通过率",
      `${fmtPct(bRun.pass_rate)} → ${fmtPct(cRun.pass_rate)}`,
      `${bRun.passed_count}/${bRun.task_count} → ${cRun.passed_count}/${cRun.task_count}`,
      passBadge
    ),
    buildKpiCard(
      "平均 Token 消耗",
      `${fmtNum(Math.round(bRun.avg_tokens))} → ${fmtNum(Math.round(cRun.avg_tokens))}`,
      `单题变化 ${d.avg_tokens_delta >= 0 ? "+" : ""}${Math.round(d.avg_tokens_delta)} tok`,
      tokBadge
    ),
    buildKpiCard(
      "P95 延迟对比",
      `${fmtMs(bRun.p95_latency_ms)} → ${fmtMs(cRun.p95_latency_ms)}`,
      `P50: ${fmtMs(bRun.p50_latency_ms)} → ${fmtMs(cRun.p50_latency_ms)}`,
      p95Badge
    ),
    buildKpiCard(
      "平均耗时 / 费用",
      `${fmtMs(bRun.avg_latency_ms)} → ${fmtMs(cRun.avg_latency_ms)}`,
      `单题费用 ${fmtUsd(bRun.avg_cost_usd)} → ${fmtUsd(cRun.avg_cost_usd)}`,
      costBadge
    )
  );

  renderEvalCharts();
  renderEvalTasksTable();
}

function renderEvalCharts() {
  if (!state.evalComparison) return;
  const cats = state.evalComparison.categories || [];
  renderEvalCategoryPassChart(
    $("eval-category-pass-chart"),
    $("eval-pass-legend"),
    cats,
    $("chart-tooltip")
  );
  renderEvalCategoryMetricChart(
    $("eval-category-metric-chart"),
    cats,
    state.evalMetric
  );
}

function renderEvalTasksTable() {
  const tbody = $("eval-tasks-tbody");
  tbody.replaceChildren();
  const tasks = state.evalComparison?.tasks || [];

  const search = $("filter-eval-search").value.trim().toLowerCase();
  const catFilter = $("filter-eval-category").value;
  const diffFilter = $("filter-eval-difficulty").value;
  const changeFilter = $("filter-eval-change").value;

  const filtered = tasks.filter((row) => {
    if (catFilter && row.category !== catFilter) return false;
    if (diffFilter && row.difficulty !== diffFilter) return false;
    if (changeFilter && row.status_change !== changeFilter) return false;
    if (search && !row.task_id.toLowerCase().includes(search) && !row.category.toLowerCase().includes(search)) {
      return false;
    }
    return true;
  });

  if (filtered.length === 0) {
    tbody.appendChild(
      el(
        "tr",
        {},
        el("td", { colSpan: "8", className: "muted-text", style: "text-align: center; padding: 20px;", textContent: "无匹配的任务明细" })
      )
    );
    return;
  }

  const changeMeta = {
    improved: ["提升 +", "badge-ok"],
    regressed: ["退步 -", "badge-err"],
    both_passed: ["均通过", "badge-subtle"],
    both_failed: ["均失败", "badge-warn"],
    single: ["单侧", "badge-subtle"],
  };

  for (const row of filtered) {
    const [chText, chClass] = changeMeta[row.status_change] || ["-", "badge-subtle"];

    const renderSide = (item) => {
      if (!item) return el("span", { className: "muted-text", textContent: "—" });
      return el(
        "div",
        {},
        el("span", {
          className: `badge ${item.passed ? "badge-ok" : "badge-err"}`,
          textContent: item.passed ? "PASS" : "FAIL",
        }),
        el("span", {
          className: "muted-text mono",
          style: "margin-left: 6px;",
          textContent: `${item.tests_passed}/${item.tests_total} · ${fmtNum(item.total_tokens)}t · ${fmtMs(item.duration_ms)}`,
        })
      );
    };

    const drillCell = el("div", { className: "drill-btns" });
    if (row.baseline?.run_id) {
      drillCell.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-ghost btn-sm",
          textContent: "Base Trace",
          onClick: () => drillDownToRun(row.baseline.run_id),
        })
      );
    }
    if (row.candidate?.run_id) {
      drillCell.appendChild(
        el("button", {
          type: "button",
          className: "btn btn-ghost btn-sm",
          textContent: "Opt Trace & Diff",
          onClick: () => drillDownToRun(row.candidate.run_id),
        })
      );
    }

    const tokDeltaText =
      row.token_delta === null || row.token_delta === undefined
        ? "—"
        : `${row.token_delta > 0 ? "+" : ""}${fmtNum(row.token_delta)}`;

    tbody.appendChild(
      el(
        "tr",
        {},
        el("td", { className: "mono", style: "font-weight: 700;", textContent: row.task_id }),
        el("td", {}, el("span", { className: "badge badge-subtle", textContent: row.category })),
        el("td", {}, el("span", { className: "badge badge-subtle", textContent: row.difficulty })),
        el("td", {}, renderSide(row.baseline)),
        el("td", {}, renderSide(row.candidate)),
        el("td", {
          className: "num mono",
          style: row.token_delta < 0 ? "color: var(--emerald);" : row.token_delta > 0 ? "color: var(--rose);" : "",
          textContent: tokDeltaText,
        }),
        el("td", {}, el("span", { className: `badge ${chClass}`, textContent: chText })),
        el("td", {}, drillCell)
      )
    );
  }
}

async function drillDownToRun(runId) {
  switchTab("runs");
  await selectRun(runId);
  switchSubtab("steps");
  showToast(`已跳转到题目关联轨迹 ${runId.slice(0, 8)}`, "info");
}

async function triggerOfflineEval() {
  const btn = $("btn-trigger-eval");
  const statusEl = $("eval-job-status");
  btn.disabled = true;
  statusEl.classList.remove("hidden");
  statusEl.textContent = "评测启动中...";

  try {
    const job = await apiFetch("/api/evals/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "mock", compare: true }),
    });
    pollEvalJob(job.job_id);
  } catch (err) {
    btn.disabled = false;
    statusEl.classList.add("hidden");
    showToast(`触发评测失败: ${err.message}`, "err");
  }
}

function pollEvalJob(jobId) {
  if (state.activeEvalJobTimer) clearInterval(state.activeEvalJobTimer);
  const btn = $("btn-trigger-eval");
  const statusEl = $("eval-job-status");

  const check = async () => {
    try {
      const job = await apiFetch(`/api/evals/jobs/${encodeURIComponent(jobId)}`);
      statusEl.textContent = `${job.status}: ${job.message || ""}`;
      if (job.status === "completed") {
        clearInterval(state.activeEvalJobTimer);
        state.activeEvalJobTimer = null;
        btn.disabled = false;
        showToast("离线 Mock A/B 评测完成！", "ok");
        await loadRunsList();
        await loadEvalTab({
          baselineId: job.baseline_eval_run_id,
          optimizedId: job.optimized_eval_run_id,
        });
        setTimeout(() => statusEl.classList.add("hidden"), 2500);
      } else if (job.status === "failed") {
        clearInterval(state.activeEvalJobTimer);
        state.activeEvalJobTimer = null;
        btn.disabled = false;
        statusEl.classList.add("hidden");
        showToast(`评测执行失败: ${job.error || "Unknown error"}`, "err");
      }
    } catch (err) {
      clearInterval(state.activeEvalJobTimer);
      state.activeEvalJobTimer = null;
      btn.disabled = false;
      statusEl.classList.add("hidden");
      showToast(`轮询评测状态失败: ${err.message}`, "err");
    }
  };

  check();
  state.activeEvalJobTimer = setInterval(check, 500);
}

/* ==================== BOOTSTRAP ==================== */

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchSubtab(btn.dataset.subtab));
  });

  $("launch-form").addEventListener("submit", handleLaunchSubmit);

  $("filter-runs-strategy").addEventListener("change", loadRunsList);
  $("filter-runs-status").addEventListener("change", loadRunsList);
  $("filter-runs-search").addEventListener("input", () => {
    clearTimeout(window.__runsSearchTimer);
    window.__runsSearchTimer = setTimeout(loadRunsList, 200);
  });

  $("btn-export-run").addEventListener("click", () => triggerJsonlDownload(state.selectedRunId));
  $("btn-open-in-trace").addEventListener("click", () => {
    if (state.selectedRunId) state.traceRunId = state.selectedRunId;
    switchTab("trace");
  });

  $("trace-run-select").addEventListener("change", (evt) => {
    if (evt.target.value) loadTraceRunDetail(evt.target.value);
  });
  $("btn-trace-export").addEventListener("click", () => triggerJsonlDownload(state.traceRunId));
  $("btn-trace-open-run").addEventListener("click", async () => {
    if (!state.traceRunId) return;
    switchTab("runs");
    await selectRun(state.traceRunId, { openDiff: true });
  });

  document.querySelectorAll("[data-tool-scope]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.toolScope = btn.dataset.toolScope;
      document.querySelectorAll("[data-tool-scope]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderToolStatsTable();
    });
  });

  $("btn-eval-compare").addEventListener("click", () => {
    const bId = $("eval-baseline-select").value;
    const oId = $("eval-optimized-select").value;
    if (bId && oId) loadEvalComparison(bId, oId);
  });

  $("btn-trigger-eval").addEventListener("click", triggerOfflineEval);

  document.querySelectorAll("[data-eval-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.evalMetric = btn.dataset.evalMetric;
      document.querySelectorAll("[data-eval-metric]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderEvalCharts();
    });
  });

  for (const id of [
    "filter-eval-search",
    "filter-eval-category",
    "filter-eval-difficulty",
    "filter-eval-change",
  ]) {
    const evtName = id === "filter-eval-search" ? "input" : "change";
    $(id).addEventListener(evtName, renderEvalTasksTable);
  }

  $("btn-refresh-all").addEventListener("click", async () => {
    await loadHealth();
    await loadRunsList();
    if (state.activeTab === "trace") await loadTraceTab();
    if (state.activeTab === "eval") await loadEvalTab();
    showToast("数据已刷新", "info");
  });

  window.addEventListener("resize", () => {
    if (state.activeTab === "eval" && state.evalComparison) {
      renderEvalCharts();
    }
  });
}

async function init() {
  initTheme();
  bindEvents();
  await loadHealth();
  await loadRunsList();
}

init();
