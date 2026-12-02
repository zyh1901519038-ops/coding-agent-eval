# Coding Agent Eval — 生产级 Coding Agent 与 Trace/Eval 评测平台

[![CI](https://github.com/zyh1901519038-ops/coding-agent-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/zyh1901519038-ops/coding-agent-eval/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live_Demo-Render_Online-46E3B7?logo=render&logoColor=white)](https://coding-agent-eval.onrender.com)

> **公网在线体验（免登录、免填 API Key）**：👉 **[https://coding-agent-eval.onrender.com](https://coding-agent-eval.onrender.com)**
> *(内置 121 条真实 Runs 与 DeepSeek 10 题 A/B 实测看板；免费托管实例休眠后首次打开约需 30 秒唤醒。)*

一个面向工程落地的本地 Coding Agent 系统，完整覆盖 **受控沙箱执行、内置工具与 Diff 安全回滚、零依赖 stdio MCP 代码智能、原子分组双上下文优化策略、SQLite WAL 全链路 Trace、30 题双模式 Eval A/B 评测** 以及 **零构建 FastAPI + SSE 本地 Web 控制台**。

支持 **零成本离线确定性复现（Mock Mode）** 与 **OpenAI / DeepSeek 兼容真实模型接入（Live Mode）**，在 Windows 与 Linux 双平台 CI（Python 3.11 / 3.12）持续验证通过。

---

## Web 控制台界面预览

### 1. Runs & Live 实时控制台（SSE 步骤流 + 语法高亮 Diff + 一键回滚）
![Runs & Live 控制台](docs/screenshots/qa_01_runs_diff.png)

### 2. Trace 可观测性监控（KPI 概览 + Waterfall 耗时瀑布图 + 分轮 Token 堆叠）
![Trace 可观测性监控](docs/screenshots/qa_02_trace_monitor.png)

### 3. Eval A/B 评测看板（Baseline vs Optimized 真实 DeepSeek 实测对比 + 单题下钻）
![Eval 评测看板](docs/screenshots/qa_03_eval_dashboard.png)

---

## 核心亮点

- **安全优先的 Windows / POSIX 原生四层强沙箱**：命令白名单 + `shell=False` 无 Metacharacter 拼接 + `sys.addaudithook` 进程内审计钩子（拦截越界文件写入与外连）+ Win32 Job Object / POSIX 进程组强杀与内存限额。
- **零依赖 stdio MCP 协议与内置 AST Server**：纯标准库实现 JSON-RPC 2.0 over stdio 客户端（`StdioMCPClient` / `MCPManager`），内置 `ast_outline`、`find_references`、`parse_pytest_output` 三个只读代码分析工具，减少整文件盲读。
- **原子分组双上下文策略（Baseline vs Optimized）**：严格保证 `assistant(tool_calls)` 与对应 `tool` 观察消息的原子完整性；`OptimizedContextStrategy` 结合历史观察值折叠（Observation Masking）、钉选式 `WorkingMemory` 工作记忆板与超预算进度摘要，在长上下文任务中显著降低 Token 消耗并防止关键信息丢失。
- **全链路可观测性与安全回滚**：基于 SQLite WAL 模式持久化 `runs`、`steps`、`diffs`、`eval_runs`、`eval_results` 五张核心表，支持实时 SSE 事件流、标准 JSONL Trace 导出，以及基于 `DiffManager` 原子快照的单文件 / 整次 Run 一键安全回滚。
- **30 题可复现双模式评测基准**：覆盖 `algorithm`、`parser`、`multi_file`、`long_context`、`testing` 5 大类 × 6 题，隔离临时工作区 + 隐藏 `pytest` 套件自动判分 + 断点续跑 + Markdown & 零外链自包含 HTML 对比报告。
- **零构建 Web 控制台**：FastAPI 后端 + 原生 ES Module 前端（无 Node/Webpack/CDN 依赖，严格 `textContent` 防 XSS，带 CSP 安全响应头），集成实时运行监视、Step Waterfall & Token 图表、Unified Diff 对比回滚与 Eval A/B 仪表盘。

---

## 系统架构

```mermaid
flowchart TB
    CLI["Unified CLI (mini-agent)<br/>demo / run / eval / serve / mcp-server / export"]
    WEB["FastAPI Web Console + SSE<br/>Runs & Live | Trace & Metrics | Eval A/B"]

    subgraph Core["Agent Core & Context Layer"]
        RUNNER["AgentRunner (Synchronous Tool Loop)"]
        CTX_BASE["BaselineContextStrategy<br/>(Atomic FIFO Window)"]
        CTX_OPT["OptimizedContextStrategy<br/>(Observation Folding + WorkingMemory + Summary)"]
        LLM["LLMClient<br/>OpenAICompatLLM / ScriptedMockLLM"]
    end

    subgraph Execution["Execution, Diff & MCP Layer"]
        REG["ToolRegistry (8 Built-in Tools)"]
        DIFF["DiffManager (Pre-write Snapshots & Rollback)"]
        SBX["NativeSandbox (4-Layer Guard)<br/>Whitelist + AuditHook + Win32 Job / POSIX PG"]
        MCP["MCPManager + StdioMCPClient"]
        AST["Built-in AST MCP Server<br/>ast_outline / find_references / parse_pytest_output"]
    end

    subgraph Storage["Observability & Evaluation Layer"]
        DB["SQLiteTraceStore (WAL Mode)<br/>runs / steps / diffs / eval_runs / eval_results"]
        EVAL["EvalRunner (30 Tasks × 5 Categories)<br/>Isolated Workspaces + Hidden Pytest Grading"]
        RPT["EvalReporter<br/>Markdown + Standalone Offline HTML"]
    end

    CLI --> RUNNER
    CLI --> EVAL
    CLI --> WEB
    CLI --> AST
    WEB --> RUNNER
    WEB --> EVAL
    WEB --> DIFF
    WEB --> DB

    RUNNER --> LLM
    RUNNER --> CTX_BASE
    RUNNER --> CTX_OPT
    RUNNER --> REG
    RUNNER --> DIFF
    RUNNER --> DB

    REG --> SBX
    REG --> DIFF
    REG --> MCP
    MCP --> AST

    EVAL --> DB
    EVAL --> RPT
```

---

## 核心工程设计

| 模块 | 关键路径 | 设计要点 |
| --- | --- | --- |
| **四层原生强沙箱** | `src/mini_agent/sandbox/` | 1) 参数向量与 Shell 元字符校验，仅允许白名单命令（`python` / `pytest` / 只读 `git`）；2) `shell=False` 避免命令注入；3) 临时隔离 `audit_guard.py` 通过 `sys.addaudithook` 限制写入仅限工作区与临时目录并默认禁止外网连接；4) Windows 使用 `CREATE_SUSPENDED` + Win32 Job Object 绑定进程树与内存上限，POSIX 使用独立进程组 `SIGKILL` 回收。另提供 `DockerSandbox` 可选后端。 |
| **工具注册表与 Diff 回滚** | `src/mini_agent/tools/` | 内置 `list_files`、`read_file`、`write_file`、`replace_in_file`（唯一匹配防误改）、`search_code`、`run_command`、`git_diff`、`rollback_file`。所有写入和命令执行前由 `DiffManager` 原子记录原始快照，支持 Unified Diff 生成、单文件回滚与整次 Run 回滚，Web 回滚接口额外校验路径穿越、驱动器盘符、ADS 与符号链接逃逸。 |
| **零依赖 stdio MCP** | `src/mini_agent/mcp/` | 纯标准库 JSON-RPC 2.0 帧编解码与子进程管理，支持 `mcp_servers.json` 外部配置和内置 `ast` Server 一键挂载；工具名统一命名空间隔离（`mcp__<server>__<tool>`），只读提示（`readOnlyHint`）自动联动 Diff 追踪策略。 |
| **双上下文管理策略** | `src/mini_agent/context/` | 将历史消息切分为不可拆分的 `AtomicUnit`（`assistant + tool_calls` 及对应 `tool` 返回），杜绝孤立 `tool` 消息导致的 API 400 错误。`OptimizedContextStrategy` 保留最近 `keep_recent_units` 轮与最新错误/测试输出原样，对更早的冗余读取进行结构化折叠，在 System Prompt 后钉选 `WorkingMemory`（已改文件、关键符号、最近测试、失败尝试），超预算时摘要早期轮次而非粗暴丢弃。 |
| **SQLite WAL Trace** | `src/mini_agent/trace/` | 线程安全连接池 + WAL 日志模式 + 外键约束，记录每次 LLM 调用、工具/MCP 调用、上下文压缩节省 Token、Diff 字节快照及评测明细；支持统一价格表成本估算与事件级 JSONL 导出。 |
| **30 题双模式 Eval** | `src/mini_agent/eval/` | 30 个独立代码修复/测试任务（`T01`–`T30`），覆盖算法、解析器、多文件重构、长上下文排障与测试补全；每题在独立临时目录运行，Agent 结束后才注入隐藏测试执行 `pytest` 判分，支持并发、断点续跑（`--resume`）与 A/B 对比报告自动生成。 |
| **零构建 Web 控制台** | `src/mini_agent/web/` | FastAPI + Uvicorn 提供 REST API 与 SSE 实时推送；前端纯 HTML/CSS/ESM JS，内置 SVG Waterfall 耗时图、Turn Token 柱状图、Unified Diff 视图与 Eval 分类对比图，无任何外部网络依赖。 |

---

## 快速开始与一键验收

### 1. 安装依赖

```bash
uv sync --dev
```

### 2. 零成本离线演示（含内置工具 + Trace 落盘 + Diff 输出）

```bash
uv run mini-agent demo
```

### 3. 运行单次 Agent 任务

```bash
# 离线 Mock 模式（无需 API Key）
uv run mini-agent run --workspace . --task "Inspect project structure" --strategy optimized --mode mock

# 真实 DeepSeek / OpenAI 兼容模式（请自行在环境中设置密钥，切勿提交到仓库）
# PowerShell:
#   $env:DEEPSEEK_API_KEY="YOUR_API_KEY"
# Bash:
#   export DEEPSEEK_API_KEY="YOUR_API_KEY"
uv run mini-agent run --workspace ./your_repo --task "修复分页边界 off-by-one 问题并运行测试" --strategy optimized --mode live
```

### 4. 运行 30 题 A/B 对比评测并生成报告

```bash
# 离线确定性 30 题全量 A/B 评测（写入 data/mini_agent.db，生成 reports/eval_compare_*.md & .html）
uv run mini-agent eval --mode mock --compare

# 仅运行指定题号子集
uv run mini-agent eval --mode mock --compare --tasks T01,T07,T19,T24
```

### 5. 启动本地 Web 控制台

```bash
uv run mini-agent serve --open
```

打开浏览器访问 `http://127.0.0.1:8000` 即可查看实时运行流、Trace 瀑布图、Unified Diff 回滚及 Eval A/B 对比面板。

### 6. 独立启动内置 AST MCP Server

```bash
uv run mini-agent mcp-server --workspace .
```

### 7. 代码检查与全量测试

```bash
uv run ruff check .
uv run pytest -v
```

---

## 30 题评测实测结果

### A. Offline Deterministic Simulation（本次实测）

> **评测模式**：`Offline Deterministic Simulation`（`uv run mini-agent eval --mode mock --compare`）  
> **说明**：确定性离线 Mock 驱动真实本地 Agent 循环、真实文件工具与 30 套隐藏 `pytest` 判分；上下文截断导致的信息丢失与重复读取均根据实际传入 `chat()` 的消息上下文确定性触发，不产生任何外部 API 费用。

#### 核心指标汇总

| 指标 | Baseline (`baseline`) | Optimized (`optimized`) | 变化 (Delta) |
| --- | ---: | ---: | ---: |
| **Pass@1** | 80.0% (24/30) | **100.0% (30/30)** | **+20.0 pp** |
| **Avg Tokens / Task** | 5,578 | **4,669** | **-16.3%** |
| **Avg Latency** | 977.6 ms | 1,062.1 ms | +8.6% |
| **P95 Latency** | 1,472.4 ms | 1,606.9 ms | +9.1% |
| **Avg Cost (USD)** | $0.000000 | $0.000000 | n/a |

#### 分类别 Pass@1 对比

| 类别 (Category) | 题数 | Baseline Pass@1 | Optimized Pass@1 | Delta |
| --- | ---: | ---: | ---: | ---: |
| `algorithm` (`T01`–`T06`) | 6 | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp |
| `parser` (`T07`–`T12`) | 6 | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp |
| `multi_file` (`T13`–`T18`) | 6 | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp |
| `long_context` (`T19`–`T24`) | 6 | 0.0% (0/6) | **100.0% (6/6)** | **+100.0 pp** |
| `testing` (`T25`–`T30`) | 6 | 100.0% (6/6) | 100.0% (6/6) | 0.0 pp |

> 在 6 道长上下文干扰任务（`T19`–`T24`）中，`Baseline` 因 FIFO 滑窗截断丢失早期关键文件内容（单题均耗约 19k–22k Tokens 且全败），而 `Optimized` 借助观察值折叠与 `WorkingMemory` 钉选在单题节省约 20%–25% Token 的同时实现 6/6 全部通过。

---

### B. Live DeepSeek LLM（真实 API 10 题分层实测）

> **评测模式**：`Live LLM`（模型 `deepseek-chat`，命令：`uv run mini-agent eval --mode live --tasks T01,T02,T07,T08,T13,T14,T19,T20,T25,T26 --compare --model deepseek-chat --concurrency 3`）  
> **评测子集**：覆盖全 5 大类的分层 10 题（每类 2 题：`T01, T02, T07, T08, T13, T14, T19, T20, T25, T26`），Token 与费用均来自 DeepSeek API 真实返回的 `usage` 字段。

#### 核心指标汇总

| 指标 | Baseline (`deepseek-chat`) | Optimized (`deepseek-chat`) | 变化 (Delta) |
| --- | ---: | ---: | ---: |
| **Pass@1** | 100.0% (10/10) | **100.0% (10/10)** | 0.0 pp |
| **Avg Tokens / Task** | 12,185 | **9,678** | **-20.6%** |
| **Avg Latency** | 10,064.5 ms | **8,548.1 ms** | **-15.1%** |
| **P95 Latency** | 18,010.6 ms | **11,469.3 ms** | **-36.3%** |
| **Avg Cost (USD)** | $0.003557 | **$0.002819** | **-20.8%** |
| **Total Cost (10 Tasks)** | $0.035570 | **$0.028190** | **-20.8%** |

#### 分类别实测对比（每类 2 题）

| 类别 (Category) | 题号 | Baseline Pass@1 | Optimized Pass@1 | 典型单题 Token 对比 (B → O) |
| --- | --- | ---: | ---: | ---: |
| `algorithm` | `T01, T02` | 100.0% (2/2) | 100.0% (2/2) | `T01`: 5,834 → 4,682 |
| `parser` | `T07, T08` | 100.0% (2/2) | 100.0% (2/2) | `T08`: 32,539 → 8,540 |
| `multi_file` | `T13, T14` | 100.0% (2/2) | 100.0% (2/2) | `T13`: 8,699 → 8,335 |
| `long_context` | `T19, T20` | 100.0% (2/2) | 100.0% (2/2) | `T20`: 25,764 → 19,568 |
| `testing` | `T25, T26` | 100.0% (2/2) | 100.0% (2/2) | `T26`: 6,462 → 5,126 |

> 在真实 `deepseek-chat` 评测中，`Optimized` 策略在保持 10/10（100%）通过率零回退的前提下，将平均 Token 消耗降低 **20.6%**、平均费用降低 **20.8%**、P95 长尾耗时降低 **36.3%**（其中复杂解析与长上下文任务 `T08`、`T20` 收益最为显著）。

---

## 目录结构

```text
src/mini_agent/
├── cli.py                 # 统一 CLI 入口（run / demo / eval / serve / mcp-server / export）
├── config.py              # Pydantic Settings 配置（环境变量自动解析）
├── schemas.py             # 跨模块共享强类型数据契约
├── core/                  # AgentRunner 主循环与双策略系统提示词
├── context/               # Baseline FIFO 与 Optimized 压缩/记忆板上下文策略
├── llm/                   # OpenAI/DeepSeek 兼容 HTTP 客户端（含重试与成本统计）与 Mock
├── sandbox/               # Windows/POSIX 四层原生沙箱 + AuditGuard + Docker 可选后端
├── tools/                 # 8 个内置工作区工具与 DiffManager 快照/回滚引擎
├── mcp/                   # 零依赖 stdio JSON-RPC MCP 客户端与内置 AST 分析 Server
├── trace/                 # SQLite WAL 持久化存储、价格表与 JSONL 导出
├── eval/                  # 30 题基准套件（fixtures/T01..T30）、EvalRunner 与 MD/HTML Reporter
└── web/                   # FastAPI 路由、SSE Broker 与零构建前端静态资源
tests/
├── test_contracts.py      # Phase 0 契约测试
├── test_sandbox.py        # 沙箱安全与资源隔离测试
├── test_tools_and_diff.py # 内置工具与 Diff 回滚测试
├── test_mcp.py            # stdio MCP 协议与 AST Server 测试
├── test_context.py        # 双上下文策略单元测试
├── test_agent_loop.py     # AgentRunner 主循环与预算守卫测试
├── test_trace_store.py    # SQLite WAL 存储与导出测试
├── test_eval_suite.py     # 30 题套件、EvalRunner 与报告测试
├── test_web_api.py        # FastAPI / SSE / 回滚安全 / CLI / CI 测试
└── test_e2e_integration.py# 全链路端到端集成测试
```
