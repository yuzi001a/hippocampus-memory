# M4 · 跨会话接手与三宿主协同

## 1. 任务接手包 (`v3core.task_handoff`)
- 入口：`assemble_task_handoff`、`build_task_handoff_from_store` 与 `V3Core.get_task_handoff` / `V3HermesProvider.get_task_handoff` / HTTP `GET /handoff`。
- 固定五段结构：`goal`、`verified_progress`、`rejected_approaches`、`open_items`、`next_step_preconditions`。
- 硬边界：
  - `claimed_done` 只进入 `unverified_claims` 与 `open_items`，绝不混入 `verified_progress`。
  - 未绑定任务 ID 的文本相似候选只进入 `candidate_matches`（`authoritative: false`）。
  - 陈旧或引用已失效主题的 checkpoint 记入 `superseded_checkpoint_fields`，不覆盖更新的事件/结论。
  - 受限 `ReadContext` 默认 fail-closed，越权条目计入 `skipped_by_scope`。
  - 历史授权提示附带 `requires_current_authorization: true`，不能替代当前宿主授权。

## 2. CRL 三模式对照与影子评估 (`v3core.crl`, `eval.m4_crl_eval`)
- 支持 `CRL_MODES = ("off", "first_turn_only", "event_driven")` 与 `shadow_only` 模式。
- 运行离线评估：`PYTHONPATH=src python -m eval.m4_crl_eval`。
- 关键性质：`event_driven` 在工具反驳假设、阶段切换、旧事故复现场景中召回命中，同时保持闲聊零误触发；`shadow_only` 与 `active` 触发时刻 100% 一致且零注入块。

## 3. 三宿主能力协商与旧端降级
- `bridge_contract.CAPABILITIES` 保持 `BRIDGE_PROTOCOL_VERSION = "b01.1"`，新增 `task_handoff: "v1"` 与 `prefetch_diagnostics: "v1"`。
- `serve.py`：未传 `include_diagnostics=true` 时 `/prefetch` 维持 `{"ok": true, "block": ...}` 兼容响应；绑定了 `project_id`/`agent_id` 的 bridge profile 对越权 `/prefetch`、`/handoff`、`/tool` 统一返回 `403`。
- `pi-adapter` / `dsh-adapter`：仅在 `/health` 握手声明对应能力时才请求诊断/接手包，遇到旧版服务端自动静默降级，不破坏既有 `block` 与消息格式。

## 4. 未测项（待真实宿主 / 提供方补验）
| 项目 | 当前验证方式 | 缺真实宿主/提供方时未测项 |
| --- | --- | --- |
| Hermes 宿主运行期 | `test_hermes_host_contract.py` + 隔离 PG16 | 真实 Hermes CLI/Gateway 对话轮次中的工具调用与自动摘要时序 |
| pi 宿主扩展运行期 | Node `fetchImpl` mock + 本地真实 `serve.py` HTTP | 真实 `pi` 编辑器进程生命周期与 session switch/fork 实机联调 |
| DSH 宿主插件运行期 | Node `fetchImpl` mock + 本地真实 `serve.py` HTTP | 真实 DSH (`deepseek-harness`) runtime `agent/pre-step` 实机联调 |
| 外部模型提供方 | 离线确定性注入与合成轨迹 | 真实远程 LLM / Embedding / Rerank 在线延迟与配额波动 |
