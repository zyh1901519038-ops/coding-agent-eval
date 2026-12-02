/**
 * Safe zero-dependency File Tree & Syntax-Highlighted Unified Diff renderer.
 * Every text fragment is mounted via TextNode / textContent (strict textContent only).
 */

const PY_KEYWORDS = new Set([
  "False", "None", "True", "and", "as", "assert", "async", "await", "break",
  "class", "continue", "def", "del", "elif", "else", "except", "finally",
  "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
  "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
]);

const JS_KEYWORDS = new Set([
  "async", "await", "break", "case", "catch", "class", "const", "continue",
  "default", "delete", "else", "export", "extends", "false", "finally", "for",
  "from", "function", "if", "import", "in", "instanceof", "let", "new", "null",
  "of", "return", "static", "super", "switch", "this", "throw", "true", "try",
  "typeof", "undefined", "var", "void", "while", "yield",
]);

const PY_BUILTINS = new Set([
  "bool", "bytes", "dict", "enumerate", "float", "int", "isinstance", "len",
  "list", "map", "max", "min", "Path", "print", "range", "set", "sorted",
  "str", "sum", "super", "tuple", "type", "ValueError", "KeyError", "RuntimeError",
]);

const TOKEN_RE =
  /(#.*$|\/\/.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|@[A-Za-z_][A-Za-z0-9_.]*|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

function detectLang(filePath) {
  const lower = (filePath || "").toLowerCase();
  if (lower.endsWith(".py")) return "py";
  if (lower.endsWith(".js") || lower.endsWith(".mjs") || lower.endsWith(".ts")) return "js";
  if (lower.endsWith(".json")) return "json";
  return "plain";
}

function appendSyntaxTokens(parent, text, lang) {
  if (!text) return;
  if (lang === "plain") {
    parent.appendChild(document.createTextNode(text));
    return;
  }

  let lastIndex = 0;
  TOKEN_RE.lastIndex = 0;
  let match;
  while ((match = TOKEN_RE.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    let cls = null;

    if ((lang === "py" && token.startsWith("#")) || (lang === "js" && token.startsWith("//"))) {
      cls = "syn-com";
    } else if (token.startsWith('"') || token.startsWith("'")) {
      cls = "syn-str";
    } else if (lang === "py" && token.startsWith("@")) {
      cls = "syn-dec";
    } else if (/^\d/.test(token)) {
      cls = "syn-num";
    } else if (lang === "py" && PY_KEYWORDS.has(token)) {
      cls = "syn-kw";
    } else if (lang === "py" && PY_BUILTINS.has(token)) {
      cls = "syn-bi";
    } else if (lang === "js" && JS_KEYWORDS.has(token)) {
      cls = "syn-kw";
    } else if (lang === "json" && (token === "true" || token === "false" || token === "null")) {
      cls = "syn-kw";
    }

    if (cls) {
      const span = document.createElement("span");
      span.className = cls;
      span.textContent = token;
      parent.appendChild(span);
    } else {
      parent.appendChild(document.createTextNode(token));
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function parseUnifiedDiff(unifiedText) {
  if (!unifiedText) return [];
  const rawLines = unifiedText.replace(/\r\n/g, "\n").split("\n");
  if (rawLines.length > 0 && rawLines[rawLines.length - 1] === "") {
    rawLines.pop();
  }

  const parsed = [];
  let oldLine = 0;
  let newLine = 0;
  const hunkRe = /^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@/;

  for (const line of rawLines) {
    if (line.startsWith("@@")) {
      const m = hunkRe.exec(line);
      if (m) {
        oldLine = Number.parseInt(m[1], 10);
        newLine = Number.parseInt(m[2], 10);
      }
      parsed.push({ kind: "hunk", oldNo: "", newNo: "", sign: "@@", code: line });
    } else if (line.startsWith("--- ") || line.startsWith("+++ ") || line.startsWith("diff --git")) {
      parsed.push({ kind: "meta", oldNo: "", newNo: "", sign: "", code: line });
    } else if (line.startsWith("+")) {
      parsed.push({ kind: "add", oldNo: "", newNo: String(newLine++), sign: "+", code: line.slice(1) });
    } else if (line.startsWith("-")) {
      parsed.push({ kind: "del", oldNo: String(oldLine++), newNo: "", sign: "-", code: line.slice(1) });
    } else if (line.startsWith(" ")) {
      parsed.push({
        kind: "ctx",
        oldNo: String(oldLine++),
        newNo: String(newLine++),
        sign: " ",
        code: line.slice(1),
      });
    } else {
      parsed.push({ kind: "meta", oldNo: "", newNo: "", sign: "", code: line });
    }
  }
  return parsed;
}

function changeBadgeLetter(changeType) {
  if (changeType === "added") return "A";
  if (changeType === "deleted") return "D";
  return "M";
}

/**
 * Render file tree, syntax-highlighted unified diff, and rollback controls.
 * @param {HTMLElement} container
 * @param {Array<object>} diffs
 * @param {{
 *   selectedPath: string | null,
 *   rollbackAvailable: boolean,
 *   onSelectFile: (path: string) => void,
 *   onRollbackAll: () => Promise<void>,
 *   onRollbackFile: (path: string) => Promise<void>,
 * }} opts
 */
export function renderDiffView(container, diffs, opts) {
  container.replaceChildren();

  if (!diffs || diffs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    const h = document.createElement("h3");
    h.textContent = "本次运行未产生文件变更";
    const p = document.createElement("p");
    p.className = "muted-text";
    p.textContent = "当 Agent 修改、创建或删除工作区文件时，此处将展示文件树、语法高亮 Diff 与一键回滚按钮。";
    empty.append(h, p);
    container.appendChild(empty);
    return;
  }

  const totalAdd = diffs.reduce((acc, d) => acc + (d.additions || 0), 0);
  const totalDel = diffs.reduce((acc, d) => acc + (d.deletions || 0), 0);
  const activeDiff =
    diffs.find((d) => d.file_path === opts.selectedPath) || diffs[0];

  // Top toolbar
  const toolbar = document.createElement("div");
  toolbar.className = "diff-toolbar";

  const summary = document.createElement("div");
  summary.className = "diff-summary-text";
  const countSpan = document.createElement("span");
  countSpan.textContent = `${diffs.length} 个变更文件`;
  const addSpan = document.createElement("span");
  addSpan.className = "diff-stat-add";
  addSpan.textContent = `+${totalAdd}`;
  const delSpan = document.createElement("span");
  delSpan.className = "diff-stat-del";
  delSpan.textContent = `-${totalDel}`;
  summary.append(countSpan, addSpan, delSpan);

  const actions = document.createElement("div");
  actions.className = "toolbar-actions";
  const rollbackAllBtn = document.createElement("button");
  rollbackAllBtn.type = "button";
  rollbackAllBtn.className = "btn btn-danger btn-sm";
  rollbackAllBtn.textContent = "一键回滚整次运行";
  rollbackAllBtn.addEventListener("click", async () => {
    if (!rollbackAllBtn.dataset.armed) {
      rollbackAllBtn.dataset.armed = "1";
      rollbackAllBtn.textContent = "再次点击确认回滚全部文件";
      setTimeout(() => {
        if (rollbackAllBtn.dataset.armed) {
          delete rollbackAllBtn.dataset.armed;
          rollbackAllBtn.textContent = "一键回滚整次运行";
        }
      }, 4000);
      return;
    }
    delete rollbackAllBtn.dataset.armed;
    rollbackAllBtn.disabled = true;
    rollbackAllBtn.textContent = "回滚中...";
    try {
      await opts.onRollbackAll();
    } finally {
      rollbackAllBtn.disabled = false;
      rollbackAllBtn.textContent = "一键回滚整次运行";
    }
  });
  if (opts.rollbackAvailable) actions.appendChild(rollbackAllBtn);
  toolbar.append(summary, actions);

  // Split view: file tree + unified diff viewer
  const split = document.createElement("div");
  split.className = "diff-split";

  const tree = document.createElement("div");
  tree.className = "diff-tree";

  for (const diff of diffs) {
    const row = document.createElement("div");
    row.className = "diff-file-row" + (diff.file_path === activeDiff.file_path ? " active" : "");

    const info = document.createElement("div");
    info.className = "diff-file-info";

    const badge = document.createElement("span");
    badge.className = `diff-file-badge ${diff.change_type || "modified"}`;
    badge.textContent = changeBadgeLetter(diff.change_type);

    const name = document.createElement("span");
    name.className = "diff-file-name";
    name.title = diff.file_path;
    name.textContent = diff.file_path;
    info.append(badge, name);

    const stat = document.createElement("span");
    stat.className = "mono";
    stat.style.fontSize = "11px";
    const sAdd = document.createElement("span");
    sAdd.className = "diff-stat-add";
    sAdd.textContent = `+${diff.additions || 0}`;
    const sSep = document.createTextNode(" ");
    const sDel = document.createElement("span");
    sDel.className = "diff-stat-del";
    sDel.textContent = `-${diff.deletions || 0}`;
    stat.append(sAdd, sSep, sDel);

    row.append(info, stat);
    row.addEventListener("click", () => opts.onSelectFile(diff.file_path));
    tree.appendChild(row);
  }

  // Right diff code pane
  const pane = document.createElement("div");
  pane.className = "diff-code-pane";

  const fileHeader = document.createElement("div");
  fileHeader.className = "diff-file-header";

  const pathWrap = document.createElement("div");
  pathWrap.className = "diff-file-info";
  const fBadge = document.createElement("span");
  fBadge.className = `diff-file-badge ${activeDiff.change_type || "modified"}`;
  fBadge.textContent = changeBadgeLetter(activeDiff.change_type);
  const fTitle = document.createElement("span");
  fTitle.textContent = activeDiff.file_path;
  pathWrap.append(fBadge, fTitle);

  const rollbackFileBtn = document.createElement("button");
  rollbackFileBtn.type = "button";
  rollbackFileBtn.className = "btn btn-ghost btn-sm";
  rollbackFileBtn.textContent = "回滚此文件";
  rollbackFileBtn.addEventListener("click", async () => {
    rollbackFileBtn.disabled = true;
    rollbackFileBtn.textContent = "回滚中...";
    try {
      await opts.onRollbackFile(activeDiff.file_path);
    } finally {
      rollbackFileBtn.disabled = false;
      rollbackFileBtn.textContent = "回滚此文件";
    }
  });

  fileHeader.appendChild(pathWrap);
  if (opts.rollbackAvailable) fileHeader.appendChild(rollbackFileBtn);

  const scrollWrap = document.createElement("div");
  scrollWrap.className = "diff-lines-scroll";

  const parsedLines = parseUnifiedDiff(activeDiff.unified_diff);
  if (parsedLines.length === 0) {
    const notice = document.createElement("div");
    notice.className = "empty-state";
    notice.textContent = "该文件无文本行差异（可能为空文件或二进制文件）。";
    scrollWrap.appendChild(notice);
  } else {
    const lang = detectLang(activeDiff.file_path);
    const table = document.createElement("table");
    table.className = "diff-table";
    const tbody = document.createElement("tbody");

    for (const item of parsedLines) {
      const tr = document.createElement("tr");
      if (item.kind === "add") tr.className = "diff-row-add";
      else if (item.kind === "del") tr.className = "diff-row-del";
      else if (item.kind === "hunk") tr.className = "diff-row-hunk";
      else if (item.kind === "meta") tr.className = "diff-row-meta";

      const tdOld = document.createElement("td");
      tdOld.className = "diff-ln";
      tdOld.textContent = item.oldNo;

      const tdNew = document.createElement("td");
      tdNew.className = "diff-ln";
      tdNew.textContent = item.newNo;

      const tdSign = document.createElement("td");
      tdSign.className = "diff-sign";
      tdSign.textContent = item.sign;

      const tdCode = document.createElement("td");
      tdCode.className = "diff-code";
      if (item.kind === "hunk" || item.kind === "meta") {
        tdCode.textContent = item.code;
      } else {
        appendSyntaxTokens(tdCode, item.code, lang);
      }

      tr.append(tdOld, tdNew, tdSign, tdCode);
      tbody.appendChild(tr);
    }

    table.appendChild(tbody);
    scrollWrap.appendChild(table);
  }

  pane.append(fileHeader, scrollWrap);
  split.append(tree, pane);
  container.append(toolbar, split);
}
