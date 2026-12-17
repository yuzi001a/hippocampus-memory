# 作用域隔离（Shared Brain + Local Bodies）与 CRL Shadow 灰度指南

本指南说明如何在保留既有个人 `default` profile（全量 `yin` 印记、历史无作用域 QA 与主题卡）的同时，安全启用多 profile 作用域隔离与 CRL（Cognitive Recall Loop）Shadow 观测。

---

## 1. 设计原则：为什么默认 profile 保持不加作用域

- **个人 `default` profile（不配置 `body.project_id` / `body.agent_id`）**：
  - 保留对历史无作用域（`scope IS NULL`）与 `global` 记忆的完整可见性；
  - 保持 E1 每日印合成（`public.yin`）与后台 `Topic V2` 整合正常运转。
- **隔离的项目 / 角色 profile（配置 `body.project_id` / `body.agent_id`）**：
  - 读写严格绑定到对应项目或智能体边界，**绝不读取**无作用域历史行或其它项目数据；
  - 跨项目读取、修正或写入（包括显式传入 `scope: global`）均会按 `SCOPE_OWNERSHIP_CONFLICT` 拒绝；
  - 当工具调用省略 `scope` 参数时，系统会自动按 `body.default_scope`（缺省归属到 `project` 或 `agent`）落库，不会泄漏到 `global`。

> [!IMPORTANT]
> 只要 profile 配置了 `body.project_id` 或 `body.agent_id`，E1 跨范围印合成会自动暂停（避免把局部项目数据混入全局个人印记）。因此建议**保留 `default` 作为个人主脑 profile**，为需要强隔离的工作区/角色新建独立 profile。

---

## 2. 数据库增量迁移（零数据重写）

在任何 profile 启用 `scoped_qa_recall: true` 或写入带 `scope` 的事件之前，先执行一次幂等增量迁移（仅新增可空列与部分索引，不改写历史行）：

```bash
python -m v3core.distribution_cli upgrade --apply
```

执行后可通过只读命令或 `v3_health` 确认 `checks.scope.schema_ready.all_ready` 为 `true`。

---

## 3. 配置示例

### 3.1 个人主脑 `default` profile（仅开启 CRL Shadow 观测）

```yaml
prefetch:
  crl_enabled: true
  crl_mode: event_driven
  crl_shadow_only: true   # 仅记录 would_trigger 统计，不注入额外上下文块
  crl_fast_lane: true
```

### 3.2 项目 / 工作区隔离 profile（例如 `proj-alpha`）

```yaml
body:
  project_id: "proj-alpha"
  agent_id: "hermes-alpha"
  host: "hermes"
  default_scope: "project"

prefetch:
  scoped_qa_recall: true
  crl_enabled: true
  crl_mode: event_driven
  crl_shadow_only: true
  crl_fast_lane: true
```

---

## 4. 验证与日常观测

1. **查看作用域与 CRL 就绪状态**：调用 `v3_health`（或查看返回 JSON）：
   - `checks.scope.mode`：`unscoped`（个人主脑）或 `scoped`（隔离 profile）
   - `checks.scope.schema_ready.all_ready`：确认 `conversation_stream` 与 `qa_pairs` 均已具备作用域列
   - `checks.crl`：确认 `shadow_only: true`、`stats.injected == 0`，并通过 `stats.would_trigger` 与 `stats.skipped_by_reason` 观察触发率（不含任何 query 原文）。
2. **查看进程级 / 会话级 CRL 统计**：
   - 进程汇总：`v3_get(target="crl_status", session_id="*")`
   - 当前会话：`v3_get(target="crl_status")`
3. **跨会话任务接手**：
   - 调用 `v3_get(target="handoff", task_id="...", session_id="...")` 获取结构化任务接手包（`TaskHandoffPacket`）。
