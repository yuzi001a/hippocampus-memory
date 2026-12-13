# M1 归属盘点与只读证据解析契约

2026-12-13 · 对应 [长期记忆路线图 M1](MEMORY-ROADMAP.zh-CN.md#m1-%C2%B7-%E5%85%88%E8%AF%81%E6%98%8E%E8%B0%81%E8%83%BD%E4%BD%BF%E7%94%A8%E5%93%AA%E6%9D%A1%E8%AF%81%E6%8D%AE) · [议题 #97](https://github.com/yuzi001a/hippocampus-memory/issues/97)

本文记录 `v3-core`（`4.21.0` 基线）从宿主事件进入、实时/导入落库到各派生层的**归属、角色与作用域传递盘点**，以及 **M1-1** 新增的只读批量证据解析器（[evidence_resolver.py](../src/v3-core/src/v3core/evidence_resolver.py)）与零写入审计脚本（[m1_provenance_audit.py](../src/v3-core/scripts/m1_provenance_audit.py)）。本阶段**零 DDL 变更、零生产写入、不改变线上读取策略**。

---

## 1. 全链路归属丢失点盘点

沿 `bridge_contract.py` → 宿主适配器 / `serve.py` → `V3Core.sync_turn` → `LiveBuffer`（`ingest.py`）→ `PgEmbedStore.insert_message`（`pg_store.py`）→ `qa_pairs` / `assistant_deliveries` / `explicit_memories` / `topic_claims` / `observation_notes` / `yin` 逐段核对，确认以下事实：

| 环节 | 现状与已发现断层 | 影响 |
| --- | --- | --- |
| **Hermes 实时写入**（`src/v3-hermes-plugin/src/v3hermes/__init__.py`） | `V3HermesProvider.sync_turn()` 调用 `self._core.sync_turn(session_id, messages)` 时**未传 `host`**，且消息未带 `session_source`。 | 实时回合落入 `host='legacy'`，`qa_pairs.source_id` 退化为 `qa_sync/<session_id>/<turn>/<id[:16]>`；`derived_invalidation` 和 `topic_evidence` 无法按精确身份回查原文，P0-A 晚到助手恢复也被关闭。 |
| **HTTP Bridge `/events`**（`serve.py`） | `_handle_events()` 虽从请求体拷贝 `project_id` / `agent_id` / `parent_event_id` / `branch_id` 到 `msg`，但**未像 `_handle_prefetch()` 那样校验与 `config.body` 的绑定关系**；随后 `V3Core.sync_turn` → `LiveBuffer.enqueue` → `pg_store.insert_message` 全部丢弃这 4 个字段，且实时路径未写 `conversation_stream.session_source`。 | 协议层的项目/Agent 归属在落库前即丢失；仅 `pi-adapter` 发送 `project_id`，`dsh-adapter` 与 `v3hermes` 均未在事件中带作用域身份。 |
| **作用域表覆盖面** | 仅 `explicit_memories`（`provenance` JSONB）与 `session_checkpoints`（`scope` / `project_id` / `agent_id` 列）记录归属；`conversation_stream`、`qa_pairs`、`assistant_deliveries`、`topics`、`topic_claims`、`observation_notes`、`yin`、`yin_paragraphs` **均无权威 `scope` / `project_id` / `agent_id` 列**。 | 受限作用域当前只能安全开放有可用归属的显式记忆，不能直接开放自动 QA、交付、主题或印。 |
| **幂等与冲突处理**（`pg_store.py`） | `_insert_message_with_identity()` 使用 `ON CONFLICT (host, session_id, event_id) DO NOTHING`。 | 同一 `(host, session_id, event_id)` 若携带互相冲突的归属元数据，会被静默忽略并报重复成功，无法在 M1-2 要求下拒绝冲突。 |

---

## 2. 六类写入与同步场景清单

| 场景 | 涉及路径 | 归属与来源状态 | M1-2 需解决的关键点 |
| --- | --- | --- | --- |
| **1. 实时对话** | `serve.py` / `v3hermes` → `sync_turn` → `LiveBuffer` → `conversation_stream` / `qa_pairs` | `serve.py` 有 `host`（如 `pi`/`dsh`）可写规范 `qa_sync/<host>/<sid>/<eid>`；`v3hermes` 缺 `host` 落入 `legacy`；全链路缺 `project_id`/`agent_id` 与实时 `session_source`。 | 绑定宿主身份、透传并落库可信归属、补齐 `v3hermes` `host` 与 `session_source`。 |
| **2. 历史导入** | `importers/qa_pairing.py`（I01）与 `tools/import_.py`（旧入口） | I01 写 `qa_import/<host>/<sid>/<q0_event_id>` 并保留 `session_source`，但合并多条连续 `user` 时丢弃第 2+ 条事件 ID，也未写 `qa_pairs.merged_event_ids`；旧 `tools/import_.py` 产生 `qa_import/state/...` 无法映射回 `conversation_stream`。 | 区分历史无范围记录与可核验导入；禁止把历史无标记内容自动推断为某项目。 |
| **3. 离线补偿与回填** | `embedding_backfill.py` / `LiveBuffer` pending 恢复 | `LiveBuffer` 10 元组保留 `host` 与 `host_turn_id`，不保留 `project_id`/`agent_id`；回填仅修补向量，不重写来源或归属。 | 确保断电/重启重放后不丢失已绑定的归属元数据。 |
| **4. 无配对回答与自主交付** | `sync_turn`（incomplete QA / `assistant_delivery.py`） | 无回答的提问只入 `conversation_stream` 不建未配对假 QA；自主交付记录 `host`、`session_id`、`trigger_event_id` 与 `event_ids`，可精确回查原文，但无 `scope`/`project_id`/`agent_id`。 | 按 `(host, session_id)` 关联可信归属，未核实前不进受限召回。 |
| **5. 助手晚到** | `sync_turn` → `_resolve_late_assistant_derivation()` | 仅对非 `legacy` 的 `host` 开启；成功追加时更新 `qa_pairs.merged_event_ids`；`v3hermes` 因缺 `host` 无法触发。 | 修复 `v3hermes` `host` 传递后统一走 P0-A 原子追加并校对作用域一致。 |
| **6. 重放与归属冲突** | `pg_store._insert_message_with_identity` / `active_memory_store.py` | `explicit_memories` 已支持同范围重试去重与跨范围隔离；`conversation_stream` 同 `(host, session_id, event_id)` 冲突目前静默 `DO NOTHING`。 | 同一 `(host, session_id, event_id)` 若声明不同归属必须报错拒绝，不得返回其他项目成功回执。 |

---

## 3. 只读批量解析与 Hermes 审计

### 3.1 批量证据解析器（`v3core.evidence_resolver.resolve_batch`）

- 纯只读、按类型批量查询（无 N+1、无 LLM、无向量/正文相似度猜测）。
- 支持 `qa`、`assistant_delivery`、`explicit_memory`、`topic_claim`、`topic`、`observation_note`、`yin`、`yin_paragraph` 八类对象，输出统一 `ResolvedEvidence`（含 `source_status`、`sources`、`roles`、`validity_status`、`recorded_at`、`relations`、`scope`、`scoped_read_allowed`、`egress_allowed`）。
- **硬约束**：来源未知（`NO_SOURCE` / `SOURCE_NOT_MAPPED`）或歧义/冲突（`SOURCE_AMBIGUOUS` / `SOURCE_IDENTITY_CONFLICT`）时，`can_dedupe_by_source()` 返回 `False`（禁止按语义相似折叠）；作用域缺失或非法时 `scoped_read_allowed=False`、`egress_allowed=False`。

### 3.2 Hermes 只读审计命令

使用安装了 `v3-core` 的 Python，在源码根目录设置环境变量 `V3CORE_AUDIT_DSN`（禁止把连接串写在命令行参数中）：

```sh
python -B src/v3-core/scripts/m1_provenance_audit.py
```

脚本会在 `REPEATABLE READ READ ONLY` 事务中验证 `SHOW transaction_read_only = 'on'` 后输出聚合 JSON（不含任何原文、标题、ID、路径或连接串）：
- `schema_capabilities`：确认当前库已启用哪些表与增量列（`host` / `event_id` / `session_source` / `merged_event_ids` 等）。
- `materials`：分别统计 `conversation_stream`、`qa_pairs`、`assistant_deliveries`、`explicit_memories`、`topic_claims`、`topics`、`observation_notes`、`yin`、`yin_paragraphs`、`session_checkpoints` 的可回溯比例、角色分布、跨宿主 `session_id` 碰撞与作用域覆盖率。

---

## 4. M1-2 写入侧来源修复与可信归属边界

- **Hermes 实时规范写入**（[v3hermes/__init__.py](../src/v3-hermes-plugin/src/v3hermes/__init__.py)）：`V3HermesProvider.sync_turn()` 显式传 `host="hermes"`，并在消息未携带 `session_source` 时透传初始化时捕获的真实宿主平台标识（浅拷贝，不篡改调用方入参），使实时 QA 生成规范 `qa_sync/hermes/<session_id>/<event_id>` 并保留 `merged_event_ids`。
- **实时 `session_source` 落库与部分升级容错**（[ingest.py](../src/v3-core/src/v3core/ingest.py)、[pg_store.py](../src/v3-core/src/v3core/pg_store.py)）：`LiveBuffer` 12 元组在持久化 marker 与 `_flush` metadata 中携带 `session_source` 与可信归属；`PgEmbedStore._insert_message_with_identity()` 写入 `conversation_stream.session_source`，并在部分升级库缺 `host_turn_id` 或 `session_source`（SQLSTATE `42703`）时仅降级缺失列、保留 `ON CONFLICT` 原子幂等。
- **HTTP Bridge 可信绑定与冲突拒绝**（[serve.py](../src/v3-core/src/v3core/serve.py)、[bridge_contract.py](../src/v3-core/src/v3core/bridge_contract.py)）：当 Bridge profile 配置了 `body.project_id` / `body.agent_id` / `body.host` 时，`/events` 与 `/checkpoints` 拒绝冲突声明（HTTP `403`）并自动补齐缺省绑定；未绑定 profile 保持原有无特权来源元数据兼容语义。同一 `(host, session_id, event_id)` 若携带与已接受/待写记录冲突的可信归属，服务端返回 `status="conflict"`（HTTP `409`），绝不返回另一项目的成功回执。

---

## 5. M1-3 增量范围迁移、PG 持久化冲突门禁与隔离矩阵

- **独立可预览增量迁移**（[m1_scope_attribution.sql](../src/v3-core/schema/m1_scope_attribution.sql)）：为 `conversation_stream` 与 `qa_pairs` 增加可空 `scope` / `project_id` / `agent_id` 列及部分索引，通过 `ALPHA_BOOTSTRAP_INCLUDE` 单源内联到 `alpha_bootstrap.sql` 与 `upgrade_v0_2.sql`；历史 `NULL` 行保持原样，禁止推断为 `global`。
- **PG 落库与跨进程冲突拒绝**（[pg_store.py](../src/v3-core/src/v3core/pg_store.py)、[v3core/__init__.py](../src/v3-core/src/v3core/__init__.py)）：仅可信绑定写入 `scope` / `project_id` / `agent_id`；缺列触发 `ScopeSchemaRequiredError`（fail-closed 不降级丢失范围），同 `(host, session_id, event_id)` 跨范围写入触发 `AttributionConflictError` / `status="conflict"`（HTTP `409`）。
- **只读解析、按类开放与隔离矩阵**（[evidence_resolver.py](../src/v3-core/src/v3core/evidence_resolver.py)、[recall_pool.py](../src/v3-core/src/v3core/recall_pool.py)、[memory_scope.py](../src/v3-core/src/v3core/memory_scope.py)）：
  - `evidence_resolver` 校验 `qa_pairs` 与 `conversation_stream` 范围一致性，不一致时标记 `SOURCE_IDENTITY_CONFLICT` 并拒绝读取与外发。
  - 新增 `prefetch.scoped_qa_recall`（默认 `false`），按先证明来源与范围、后放开召回的顺序受控开放；未绑定读取端与全局整合（`observer` / `topic_v2` / `e1`）严格排除带范围行，缓存键纳入 `ReadContext` 隔离热切换，重排外发继续受 `allowed_scopes` 白名单门控。
