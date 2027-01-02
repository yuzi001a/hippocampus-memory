<div align="center">

# Hippocampus（海马）

### Give an agent a past.

**基于 PostgreSQL + pgvector 的 Local-first、可追溯 AI Agent 长期记忆引擎 — 支持多项目强隔离与通用 Scoped MCP Gateway。**

[![Release](https://img.shields.io/badge/release-v4.27.0-blue)](https://github.com/yuzi001a/hippocampus-memory/releases/tag/v4.27.0)
[![Status](https://img.shields.io/badge/status-public%20beta-brightgreen)](docs/STATUS.md)
[![License](https://img.shields.io/badge/license-AGPL--3.0%20%2F%20MIT-blue)](LICENSE)
[![MCP](https://img.shields.io/badge/MCP-stdio%20%26%20Streamable%20HTTP-purple)](docs/FUTURE-UNIVERSAL-MCP-GATEWAY.md)
[![DSH](https://img.shields.io/badge/DeepSeek%20Harness-auto%20memory-success)](packages/dsh-adapter/README.md)
[![pi](https://img.shields.io/badge/pi-auto%20memory-success)](packages/pi-adapter/README.md)

[开始安装](docs/INSTALL.zh-CN.md) · [English](README.md) · [它是怎么工作的](docs/ARCHITECTURE-OVERVIEW.md) · [当前状态](docs/STATUS.md)

</div>

---

## 一个长期合作的 Agent，不该每次醒来都像陌生人

你可能已经和一个 Agent 一起工作了几天、几周，甚至更久。

它知道项目做到哪了，知道之前为什么这么决定，也逐渐知道你喜欢什么样的工作方式。

然后，新 Session 开始了。

很多东西又得从头讲。

Hippocampus 想解决的就是这件事：把真正发生过的对话保存下来，在后续会话需要的时候自动找回来，而且尽量保留“这段记忆到底来自哪里”的线索。

```text
Session A
你：这个项目内部代号叫“北斗七号”。

        ↓  Hippocampus 记住了

新的 Session
你：之前那个项目代号是什么？

Agent：北斗七号。
       ↳ 来自之前那次对话
```

在已经支持自动记忆的宿主里，正常使用不需要手动调用 `remember` 或 `search`。

---

## Hippocampus 想解决的，不只是“存聊天记录”

### 🧠 让记忆跨 Session 留下来

它可以自动记录真实的用户/助手消息，并在后续对话需要时把相关过去召回到当前上下文。

### 🔎 一段记忆，应该还能找到它从哪来

Hippocampus 不希望长期记忆最后变成一堆“看起来像真的总结”。

召回出来的内容应该尽量保留来源关系，必要时能继续追到原始对话。

### ♻️ 过去要保存，但对过去的理解可以改变

原始历史和后来的总结、Embedding、Topic、观察笔记不是一回事。

**来源尽量不动，解释允许重建。**

因为遗忘很麻烦，但“非常自信地记错”可能更糟。

### 🏠 Local-first

长期记忆数据由你自己控制。Embedding、rerank、LLM 等外部 provider 都是显式配置、按需启用。

### 🧩 不绑死一个 Agent

记忆核心和宿主适配分开。不同 Agent 通过薄 adapter 接入同一套记忆能力。

---

## 目前支持哪些 Agent

| Agent 宿主 | 当前体验 |
| --- | --- |
| **MCP 客户端**（Claude Code / Codex / Cursor / Antigravity） | **Scoped MCP Gateway。** 支持 `stdio` 与零依赖 Streamable HTTP（`2025-03-26` / `2025-06-18`），暴露 7 个聚焦工具（`memory_recall`、`memory_remember`、`memory_correct`、`memory_checkpoint`、`memory_handoff`、`memory_timeline`、`memory_status`），通过 Bearer Token 锁定身份与权限等级（`read_only` / `scoped_write` / `full`）。 |
| **DeepSeek Harness（DSH）** | **自动记忆。** 自动记录用户/助手消息，并在当前轮自动召回相关历史；支持握手期 scope 门禁与 5xx/超时传输退避。 |
| **pi** | **自动记忆。** 自动记录已持久化消息，每次用户输入最多自动召回一次；支持握手期 scope 门禁与 5xx/超时传输退避。 |
| **Hermes Agent** | 通过 `v3-hermes-plugin` 接入，已完成生命周期防死锁与冷启动预算加固。 |

当前实测版本、证据范围和已知限制统一放在 [STATUS.md](docs/STATUS.md)，首页不再堆验收报告。

---

## v4.27.0 核心能力一览

- **严格多项目 / 多 Agent 隔离（fail-closed）** — scoped 读者绝不可读取 `default` 无 scope 历史、跨项目数据或同 `session_id` 碰撞的检查点与记忆。
- **统一防回声引擎 & 零 PII / 密钥日志脱敏** — `v3core.anti_echo` 对未闭合标签执行 fail-closed 截断并在全写入口拦截回声再写入（`ECHO_RECAPTURE_REJECTED`）；集中式脱敏护栏覆盖 20 个核心模块，屏蔽 DSN、Token、密钥与 OS 用户名。
- **保留来源的 Topic V2 与派生失效传播** — 结构化主题主张与 `effective_at` 时间线，提交后联动清理缓存并阻止已失效/被取代记忆复活。
- **跨会话 Checkpoint 与 Task Handoff** — 将已验证任务进展与过期的待办/背景记忆分离，避免旧问题污染新会话。
- **一键旧历史导入 & 故障自愈补写** — 幂等导入本地历史，后台定时扫盘重放因 PostgreSQL 故障暂存磁盘 outbox 的 QA 写入，无需重启宿主。

---

## 旧聊天也不应该白白丢掉

如果一个长期记忆插件只能“从今天开始记”，那它对很多老用户的价值会打折。

Hippocampus 现在已经具备 **一条命令导入旧历史**：

- **Hermes**：`state.db`、JSONL、JSON；
- **DeepSeek Harness（DSH）**：本地 `session.v*.jsonl.zstd` 历史；
- **pi**：本地 Session JSONL；
- **用户整理的记忆文件**：`MEMORY.md`、`USER.md`、`SOUL.md`、`AGENTS.md` 等 Markdown。

```bash
hippocampus import auto --dry-run   # 自动发现并预览
hippocampus import auto             # 导入支持的本地历史
```

基础导入不需要 LLM 或 embedding provider，可重复执行不重复写入，并保留来源关系。详见 [旧历史导入说明](docs/IMPORT.md)。

---

## 一张图看懂

```text
                        你的 Agent
      MCP（Claude Code · Codex · Cursor · Antigravity）
                    DSH · pi · Hermes
                           │
                   真实对话 / MCP 调用
                           │
                           ▼
                    ┌───────────────┐
                    │  Hippocampus  │
                    │               │
                    │   记录过去    │
                    │   找回过去    │
                    │   追溯来源    │
                    └───────┬───────┘
                            │
                    ┌───────┴────────┐
                    │                │
                    ▼                ▼
                 原始来源          派生记忆
                发生了什么        可能意味着什么
                    │                │
                    └───────┬────────┘
                            ▼
                        未来 Session
```

Hippocampus 最重要的区分其实就一句话：

> **当时发生了什么、系统后来怎么理解、模型此刻相信什么，不是同一件事。**

这也是整个项目后面很多设计的出发点。

---

## 怎么开始

Hippocampus 现已进入 **Public Beta（`v4.27.0`）**，通过全平台 CI（Linux/PG16+pgvector、Node 22、Windows、macOS），并在 [GitHub Releases](https://github.com/yuzi001a/hippocampus-memory/releases/tag/v4.27.0) 提供与包版本一致的发布包。

**第一步：安装 Core**

按 [中文安装说明](docs/INSTALL.zh-CN.md) 完成核心环境和存储初始化。

**第二步：选择你的 Agent**

- **通用 MCP Gateway**（Claude Code / Codex / Cursor / Antigravity）：
  ```bash
  v3-core mcp --transport stdio                               # 本地单宿主接入
  v3-core mcp --transport http --host 127.0.0.1 --port 39091  # 多宿主共享 Streamable HTTP
  ```
- [DeepSeek Harness](packages/dsh-adapter/README.md)
- [pi](packages/pi-adapter/README.md)
- [Hermes Agent](src/v3-hermes-plugin/README.md)

**第三步：正常使用，然后在新的 Session 里问起以前的事情**

如果召回命中，Hippocampus 会把相关过去带回当前上下文，并保留来源关系。

其他说明：

[配置](docs/CONFIGURATION.md) · [备份与恢复](docs/BACKUP-RESTORE.md) · [升级](docs/UPGRADE.md)

---

## 为什么不直接用向量数据库？

因为长期记忆的问题远不只是“相似度搜错了一个 chunk”。

真正长期使用后，还会遇到：

- 原始聊天到底有没有完整保存；
- 重试以后是不是同一句话存了两遍；
- 一个事实后来变了，旧事实怎么办；
- 摘要会不会越总结越偏；
- 换模型以后，派生记忆能不能重建；
- 记忆后端挂了，Agent 会不会跟着一起挂。

所以 Hippocampus 把向量召回看成一种工具，而不是“长期记忆”的全部定义。

---

## 它不是从 benchmark 开始的

这个项目最开始来自真实的长期 Agent 使用。

最初的问题是：

> “怎么让它别忘？”

后来慢慢变成：

> **“怎么让它记住，同时别把记忆和证据混成一件事？”**

一个实际的检验是，项目方案改过几次之后，新会话能否接着最新的决定工作，同时讲清当初为什么选了旧方案。

完整的思路演变见 [为什么做 Hippocampus](docs/WHY_HIPPOCAMPUS.md)。

---

## 项目现在走到哪了

**已经完成（`v4.27.0`）：**PostgreSQL + pgvector 核心持久化 · 通用 Scoped MCP Gateway（`stdio` & Streamable HTTP） · pi 与 DSH 自动记忆 · Hermes 插件 · 多项目/多 Agent 强隔离 · 统一防回声与全局脱敏 · Topic V2 与 M03 派生失效传播 · 跨会话 Checkpoint / Task Handoff · 一键旧历史导入 · 磁盘 outbox 自动补写 · 6 阶段 PG16 端到端验收测试。

新的[开发计划草案](docs/MEMORY-ROADMAP.zh-CN.md)从跨会话任务验收开始，覆盖重复转述、自动纠错和跨宿主隔离。[研究笔记](docs/MEMORY-RESEARCH.zh-CN.md)记录了同类系统的做法、评测结果和技术取舍。

维护中的技术状态见 [STATUS.md](docs/STATUS.md)。

---

## 评测

Hippocampus 也跑过 LoCoMo 长期记忆评测，作为研究信号：

| 设置 | 得分 |
| --- | ---: |
| Hippocampus | **69.97%** |
| 无长期记忆 | **6.85%** |
| Gold context 参考 | **75.84%** |

Benchmark 不等于真实长期使用质量。完整协议和限制见 [LoCoMo 评测](docs/evaluation/locomo-recall-v2.md)。

---

## 文档

**想用起来：** [安装](docs/INSTALL.zh-CN.md) · [配置](docs/CONFIGURATION.md) · [当前状态](docs/STATUS.md) · [已知限制](docs/KNOWN-LIMITATIONS.md)

**想研究实现：** [架构](docs/ARCHITECTURE-OVERVIEW.md) · [隐私/数据流](docs/PRIVACY-DATA-FLOW.md) · [完整文档索引](docs/README.md)

**想知道为什么做：** [WHY_HIPPOCAMPUS](docs/WHY_HIPPOCAMPUS.md) · [与其他方案比较](docs/COMPARISON.zh-CN.md)

---

## Public Beta

Hippocampus `v4.27.0` 仍在持续迭代，已具备 Linux（PostgreSQL 16 + pgvector + Node 22）、Windows 与 macOS 全平台自动 CI。当前自托管部署仍偏开发者向，也不是仓库里所有实验性路径都已经属于对外支持能力。

这个首页只写我们目前愿意承担的产品承诺，不把“代码里存在”自动等同于“已经支持”。

---

## 参与项目

欢迎 Issue 和 Pull Request。开发约定见 [CONTRIBUTING.md](CONTRIBUTING.md)，安全问题见 [SECURITY.md](SECURITY.md)。

## 开源协议

- 核心引擎（`src/v3-core`）、Hermes 插件（`src/v3-hermes-plugin`）及本仓库默认协议：**AGPL-3.0-or-later** — 见 [LICENSE](LICENSE)。
- 薄宿主适配器（`packages/dsh-adapter`、`packages/pi-adapter`）：**MIT** — 见 [packages/dsh-adapter/LICENSE](packages/dsh-adapter/LICENSE) 与 [packages/pi-adapter/LICENSE](packages/pi-adapter/LICENSE)。

<div align="center">

**Give an agent a past — 但别让它忘记，这段过去是从哪里来的。**

</div>
