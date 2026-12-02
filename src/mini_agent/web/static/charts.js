/**
 * Zero-dependency SVG + HiDPI Canvas charts for Trace Waterfall, Per-Turn Tokens,
 * and 5-Category Eval Comparison. All labels use textContent / Canvas fillText (XSS-safe).
 */

const SVG_NS = "http://www.w3.org/2000/svg";

const STEP_COLORS = {
  llm_call: "#818cf8",
  tool_call: "#34d399",
  mcp_call: "#c084fc",
  context_compact: "#fbbf24",
  final: "#38bdf8",
};

const CATEGORY_LABELS = {
  algorithm: "算法排障",
  parser: "解析器",
  multi_file: "多文件重构",
  long_context: "长上下文",
  testing: "单测回归",
};

function cssVar(name, fallback) {
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}

function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) {
    node.textContent = String(text);
  }
  return node;
}

function renderLegend(legendEl, items) {
  if (!legendEl) return;
  legendEl.replaceChildren();
  for (const item of items) {
    const span = document.createElement("span");
    span.className = "legend-item";
    const swatch = document.createElement("span");
    swatch.className = "legend-swatch";
    swatch.style.background = item.color;
    const label = document.createElement("span");
    label.textContent = item.label;
    span.append(swatch, label);
    legendEl.appendChild(span);
  }
}

function bindTooltip(target, tooltipEl, text) {
  if (!tooltipEl) return;
  target.style.cursor = "pointer";
  target.addEventListener("mouseenter", (evt) => {
    tooltipEl.textContent = text;
    tooltipEl.classList.remove("hidden");
    positionTooltip(tooltipEl, evt);
  });
  target.addEventListener("mousemove", (evt) => {
    positionTooltip(tooltipEl, evt);
  });
  target.addEventListener("mouseleave", () => {
    tooltipEl.classList.add("hidden");
  });
}

function positionTooltip(tooltipEl, evt) {
  const pad = 12;
  const x = Math.min(window.innerWidth - 290, evt.clientX + pad);
  const y = Math.min(window.innerHeight - 120, evt.clientY + pad);
  tooltipEl.style.left = `${Math.max(8, x)}px`;
  tooltipEl.style.top = `${Math.max(8, y)}px`;
}

function renderEmptyChart(container, msg) {
  container.replaceChildren();
  const box = document.createElement("div");
  box.className = "empty-state";
  box.style.padding = "36px 12px";
  const p = document.createElement("p");
  p.className = "muted-text";
  p.textContent = msg;
  box.appendChild(p);
  container.appendChild(box);
}

/**
 * 1. Single-Run Waterfall Timing Chart (SVG)
 */
export function renderWaterfallChart(container, legendEl, waterfall, tooltipEl) {
  renderLegend(legendEl, [
    { label: "LLM", color: STEP_COLORS.llm_call },
    { label: "Tool", color: STEP_COLORS.tool_call },
    { label: "MCP", color: STEP_COLORS.mcp_call },
    { label: "Compact", color: STEP_COLORS.context_compact },
    { label: "Final", color: STEP_COLORS.final },
  ]);

  if (!waterfall || waterfall.length === 0) {
    renderEmptyChart(container, "暂无步骤耗时数据");
    return;
  }

  container.replaceChildren();
  const width = 620;
  const leftPad = 148;
  const rightPad = 68;
  const topPad = 24;
  const rowHeight = 28;
  const height = Math.max(180, topPad + waterfall.length * rowHeight + 24);
  const plotW = width - leftPad - rightPad;

  const totalMs = Math.max(
    1,
    ...waterfall.map((w) => (w.start_ms || 0) + (w.duration_ms || 0))
  );

  const textCol = cssVar("--text-secondary", "#94a3b8");
  const primaryCol = cssVar("--text-primary", "#f1f5f9");
  const gridCol = cssVar("--border", "#243045");
  const errCol = cssVar("--rose", "#fb7185");

  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Waterfall chart" });

  // Vertical time grid
  const ticks = 4;
  for (let i = 0; i <= ticks; i++) {
    const ratio = i / ticks;
    const x = leftPad + ratio * plotW;
    svg.appendChild(
      svgEl("line", {
        x1: x,
        y1: topPad - 4,
        x2: x,
        y2: height - 18,
        stroke: gridCol,
        "stroke-dasharray": i === 0 ? "" : "3,3",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x,
          y: topPad - 8,
          fill: textCol,
          "font-size": 10,
          "text-anchor": "middle",
        },
        `${Math.round(totalMs * ratio)}ms`
      )
    );
  }

  waterfall.forEach((item, idx) => {
    const y = topPad + idx * rowHeight;
    const rawLabel = `T${item.turn || 0} · ${item.label || item.step_type}`;
    const shortLabel = rawLabel.length > 20 ? `${rawLabel.slice(0, 19)}…` : rawLabel;

    svg.appendChild(
      svgEl(
        "text",
        {
          x: leftPad - 8,
          y: y + 16,
          fill: item.ok === false ? errCol : primaryCol,
          "font-size": 11,
          "text-anchor": "end",
        },
        shortLabel
      )
    );

    const x = leftPad + ((item.start_ms || 0) / totalMs) * plotW;
    const barW = Math.max(5, ((item.duration_ms || 0) / totalMs) * plotW);
    const fill = item.ok === false ? errCol : STEP_COLORS[item.step_type] || "#38bdf8";

    const rect = svgEl("rect", {
      x,
      y: y + 4,
      width: Math.min(barW, leftPad + plotW - x),
      height: 18,
      rx: 4,
      fill,
      opacity: 0.92,
    });

    const tip = [
      `Step: ${item.label || item.step_type} (${item.step_type})`,
      item.tool_source ? `Source: ${item.tool_source}` : null,
      `Turn: ${item.turn} | Status: ${item.ok === false ? "Error" : "OK"}`,
      `Offset: ${item.start_ms} ms | Duration: ${item.duration_ms} ms`,
      item.prompt_tokens || item.completion_tokens
        ? `Tokens: ${item.prompt_tokens} in / ${item.completion_tokens} out`
        : null,
    ]
      .filter(Boolean)
      .join("\n");

    bindTooltip(rect, tooltipEl, tip);
    svg.appendChild(rect);

    svg.appendChild(
      svgEl(
        "text",
        {
          x: Math.min(width - 4, x + barW + 6),
          y: y + 16,
          fill: textCol,
          "font-size": 10,
        },
        `${item.duration_ms}ms`
      )
    );
  });

  container.appendChild(svg);
}

/**
 * 2. Per-Turn Stacked Token Chart (SVG)
 */
export function renderTurnTokensChart(container, legendEl, turns, tooltipEl) {
  renderLegend(legendEl, [
    { label: "Prompt", color: "#38bdf8" },
    { label: "Completion", color: "#818cf8" },
    { label: "Saved (Compact)", color: "#34d399" },
  ]);

  if (!turns || turns.length === 0) {
    renderEmptyChart(container, "暂无分轮 Token 统计数据");
    return;
  }

  container.replaceChildren();
  const width = 560;
  const height = 250;
  const pad = { top: 20, right: 20, bottom: 34, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxVal = Math.max(
    10,
    ...turns.map((t) => (t.prompt_tokens || 0) + (t.completion_tokens || 0) + (t.saved_tokens || 0))
  );

  const textCol = cssVar("--text-secondary", "#94a3b8");
  const gridCol = cssVar("--border", "#243045");
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Turn tokens chart" });

  // Horizontal grid
  for (let i = 0; i <= 4; i++) {
    const ratio = i / 4;
    const y = pad.top + plotH - ratio * plotH;
    svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: width - pad.right, y2: y, stroke: gridCol }));
    svg.appendChild(
      svgEl(
        "text",
        { x: pad.left - 8, y: y + 3, fill: textCol, "font-size": 10, "text-anchor": "end" },
        Math.round(maxVal * ratio).toLocaleString()
      )
    );
  }

  const slotW = plotW / turns.length;
  const barW = Math.min(46, Math.max(14, slotW * 0.56));

  turns.forEach((turn, idx) => {
    const cx = pad.left + slotW * idx + slotW / 2;
    const x = cx - barW / 2;
    const pVal = turn.prompt_tokens || 0;
    const cVal = turn.completion_tokens || 0;
    const sVal = turn.saved_tokens || 0;

    const pH = (pVal / maxVal) * plotH;
    const cH = (cVal / maxVal) * plotH;
    const sH = (sVal / maxVal) * plotH;

    let currentY = pad.top + plotH;
    const tip = [
      `Turn ${turn.turn}`,
      `Prompt: ${pVal.toLocaleString()} tokens`,
      `Completion: ${cVal.toLocaleString()} tokens`,
      `Saved by Compaction: ${sVal.toLocaleString()} tokens`,
      `Turn Latency: ${turn.latency_ms || 0} ms`,
    ].join("\n");

    if (pH > 0) {
      currentY -= pH;
      const r = svgEl("rect", { x, y: currentY, width: barW, height: pH, fill: "#38bdf8", rx: 2 });
      bindTooltip(r, tooltipEl, tip);
      svg.appendChild(r);
    }
    if (cH > 0) {
      currentY -= cH;
      const r = svgEl("rect", { x, y: currentY, width: barW, height: cH, fill: "#818cf8", rx: 2 });
      bindTooltip(r, tooltipEl, tip);
      svg.appendChild(r);
    }
    if (sH > 0) {
      currentY -= sH;
      const r = svgEl("rect", {
        x,
        y: currentY,
        width: barW,
        height: sH,
        fill: "#34d399",
        opacity: 0.45,
        stroke: "#34d399",
        "stroke-dasharray": "3,2",
        rx: 2,
      });
      bindTooltip(r, tooltipEl, tip);
      svg.appendChild(r);
    }

    svg.appendChild(
      svgEl(
        "text",
        { x: cx, y: height - 10, fill: textCol, "font-size": 11, "text-anchor": "middle" },
        `Turn ${turn.turn}`
      )
    );
  });

  container.appendChild(svg);
}

/**
 * 3. Eval 5-Category Grouped Pass@1 Chart (SVG)
 */
export function renderEvalCategoryPassChart(container, legendEl, categories, tooltipEl) {
  renderLegend(legendEl, [
    { label: "Baseline", color: "#94a3b8" },
    { label: "Optimized", color: "#34d399" },
  ]);

  if (!categories || categories.length === 0) {
    renderEmptyChart(container, "暂无分类通过率数据");
    return;
  }

  container.replaceChildren();
  const width = 560;
  const height = 260;
  const pad = { top: 24, right: 16, bottom: 42, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const textCol = cssVar("--text-secondary", "#94a3b8");
  const primaryCol = cssVar("--text-primary", "#f1f5f9");
  const gridCol = cssVar("--border", "#243045");

  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Category Pass@1 chart" });

  for (let pct = 0; pct <= 100; pct += 25) {
    const y = pad.top + plotH - (pct / 100) * plotH;
    svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: width - pad.right, y2: y, stroke: gridCol }));
    svg.appendChild(
      svgEl(
        "text",
        { x: pad.left - 8, y: y + 3, fill: textCol, "font-size": 10, "text-anchor": "end" },
        `${pct}%`
      )
    );
  }

  const slotW = plotW / categories.length;
  const barW = Math.min(28, slotW * 0.28);
  const gap = 6;

  categories.forEach((cat, idx) => {
    const cx = pad.left + slotW * idx + slotW / 2;
    const bPct = Math.round((cat.baseline_pass_rate || 0) * 100);
    const cPct = Math.round((cat.candidate_pass_rate || 0) * 100);

    const bH = (bPct / 100) * plotH;
    const cH = (cPct / 100) * plotH;

    const tip = [
      `类别: ${CATEGORY_LABELS[cat.category] || cat.category} (${cat.category})`,
      `Baseline: ${cat.baseline_passed}/${cat.baseline_total} (${bPct}%)`,
      `Optimized: ${cat.candidate_passed}/${cat.candidate_total} (${cPct}%)`,
      `Delta: ${cat.pass_rate_delta_pp >= 0 ? "+" : ""}${cat.pass_rate_delta_pp} pp`,
    ].join("\n");

    const bRect = svgEl("rect", {
      x: cx - barW - gap / 2,
      y: pad.top + plotH - bH,
      width: barW,
      height: Math.max(2, bH),
      rx: 4,
      fill: "#94a3b8",
    });
    bindTooltip(bRect, tooltipEl, tip);
    svg.appendChild(bRect);

    const cRect = svgEl("rect", {
      x: cx + gap / 2,
      y: pad.top + plotH - cH,
      width: barW,
      height: Math.max(2, cH),
      rx: 4,
      fill: "#34d399",
    });
    bindTooltip(cRect, tooltipEl, tip);
    svg.appendChild(cRect);

    svg.appendChild(
      svgEl(
        "text",
        { x: cx - barW / 2 - gap / 2, y: pad.top + plotH - bH - 5, fill: textCol, "font-size": 10, "text-anchor": "middle" },
        `${bPct}%`
      )
    );
    svg.appendChild(
      svgEl(
        "text",
        { x: cx + barW / 2 + gap / 2, y: pad.top + plotH - cH - 5, fill: primaryCol, "font-size": 10, "font-weight": 600, "text-anchor": "middle" },
        `${cPct}%`
      )
    );

    svg.appendChild(
      svgEl(
        "text",
        { x: cx, y: height - 18, fill: primaryCol, "font-size": 11, "text-anchor": "middle" },
        CATEGORY_LABELS[cat.category] || cat.category
      )
    );
    svg.appendChild(
      svgEl(
        "text",
        { x: cx, y: height - 5, fill: textCol, "font-size": 9, "text-anchor": "middle" },
        cat.category
      )
    );
  });

  container.appendChild(svg);
}

/**
 * 4. Eval 5-Category Resource / Latency Grouped Bar Chart (HiDPI Canvas)
 */
export function renderEvalCategoryMetricChart(container, categories, metricKey) {
  if (!categories || categories.length === 0) {
    renderEmptyChart(container, "暂无分类指标数据");
    return;
  }

  container.replaceChildren();
  const canvas = document.createElement("canvas");
  container.appendChild(canvas);

  const dpr = window.devicePixelRatio || 1;
  const cssW = Math.max(420, container.clientWidth || 540);
  const cssH = 260;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.width = `${cssW}px`;
  canvas.style.height = `${cssH}px`;

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(dpr, dpr);

  const textCol = cssVar("--text-secondary", "#94a3b8");
  const primaryCol = cssVar("--text-primary", "#f1f5f9");
  const gridCol = cssVar("--border", "#243045");

  const baseField = metricKey === "latency" ? "baseline_avg_latency_ms" : "baseline_avg_tokens";
  const candField = metricKey === "latency" ? "candidate_avg_latency_ms" : "candidate_avg_tokens";
  const unit = metricKey === "latency" ? "ms" : "";

  const pad = { top: 28, right: 16, bottom: 42, left: 56 };
  const plotW = cssW - pad.left - pad.right;
  const plotH = cssH - pad.top - pad.bottom;

  const maxVal = Math.max(
    10,
    ...categories.flatMap((c) => [c[baseField] || 0, c[candField] || 0])
  );

  ctx.clearRect(0, 0, cssW, cssH);
  ctx.font = "11px ui-sans-serif, system-ui, sans-serif";

  // Grid lines
  for (let i = 0; i <= 4; i++) {
    const ratio = i / 4;
    const y = pad.top + plotH - ratio * plotH;
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(cssW - pad.right, y);
    ctx.stroke();

    ctx.fillStyle = textCol;
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(maxVal * ratio).toLocaleString()}${unit}`, pad.left - 8, y + 4);
  }

  // Mini legend top-right
  ctx.textAlign = "left";
  ctx.fillStyle = "#94a3b8";
  ctx.fillRect(cssW - 156, 6, 10, 10);
  ctx.fillStyle = textCol;
  ctx.fillText("Baseline", cssW - 142, 15);
  ctx.fillStyle = "#38bdf8";
  ctx.fillRect(cssW - 84, 6, 10, 10);
  ctx.fillStyle = textCol;
  ctx.fillText("Optimized", cssW - 70, 15);

  const slotW = plotW / categories.length;
  const barW = Math.min(26, slotW * 0.28);
  const gap = 6;

  categories.forEach((cat, idx) => {
    const cx = pad.left + slotW * idx + slotW / 2;
    const bVal = cat[baseField] || 0;
    const cVal = cat[candField] || 0;

    const bH = (bVal / maxVal) * plotH;
    const cH = (cVal / maxVal) * plotH;

    ctx.fillStyle = "#94a3b8";
    ctx.fillRect(cx - barW - gap / 2, pad.top + plotH - bH, barW, Math.max(2, bH));

    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(cx + gap / 2, pad.top + plotH - cH, barW, Math.max(2, cH));

    ctx.textAlign = "center";
    ctx.fillStyle = textCol;
    ctx.font = "10px ui-monospace, Consolas, monospace";
    ctx.fillText(Math.round(bVal).toLocaleString(), cx - barW / 2 - gap / 2, pad.top + plotH - bH - 5);
    ctx.fillStyle = primaryCol;
    ctx.fillText(Math.round(cVal).toLocaleString(), cx + barW / 2 + gap / 2, pad.top + plotH - cH - 5);

    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    ctx.fillStyle = primaryCol;
    ctx.fillText(CATEGORY_LABELS[cat.category] || cat.category, cx, cssH - 18);
    ctx.font = "9px ui-monospace, Consolas, monospace";
    ctx.fillStyle = textCol;
    ctx.fillText(cat.category, cx, cssH - 5);
  });
}
