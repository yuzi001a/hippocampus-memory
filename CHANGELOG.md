# Changelog — Hippocampus

> **Pre-release history note:** the historical tool-surface framing and
> the SQLite-mirror-based card-store path are **not** the supported
> alpha contract. They are referenced in this changelog only as
> historical background, not as current behavior.

---

## [4.27.1] - 2027-01-02

- **热修复：已有数据库执行 `upgrade_v0_2.sql` 的建索引顺序缺陷**：
  - 修复老库（`derived_memory_invalidations` 表已存在但尚无 `rebuilt_from_memory_id` 列）执行 `hippocampus upgrade --apply` 时因 `CREATE TABLE IF NOT EXISTS` 为空操作、导致部分索引先于 `ADD COLUMN IF NOT EXISTS` 执行而触发 `UndefinedColumn` 回滚的问题；
  - 将 `ALTER TABLE public.derived_memory_invalidations ADD COLUMN IF NOT EXISTS rebuilt_from_memory_id TEXT;` 前置到 `derived_memory_invalidations.sql`（根副本与打包副本逐字节 LF 一致）的部分索引创建语句之前，并在 `test_m03_derived_invalidation_schema.py` 新增顺序回归测试。

## [4.27.0] - 2027-01-02

- **Public Beta 里程碑与版本统一**：统一 GitHub Release Tag（`v4.27.0`）与 `v3-core` / `v3-hermes-plugin` 包版本，告别长期停留在 `v0.2.8` 的旧标签。本版完整汇入 `#169`–`#220` 共 45 个可靠性、安全、性能与测试加固 PR。
- **零静默丢记忆与故障自愈**：
  - 修复历史导入 SQL 注释 `%` 转义导致 0 写入、多 profile 路由错库等 P0 问题；
  - 修复 DSH/pi 正常用户消息被误判丢弃、以及迟到助手回复的 `fb:`/`ts:` 影子锚点丢失（改用 `find_reliable_user_event_id` 锚定规范 provider `event_id`）；
  - 新增后台 flush worker 磁盘 outbox 定时重放（`_sweep_pending_qa_markers`，每 15 秒扫盘补发失败的 QA 标记，无需重启插件），并按 `job_id` 去重 LiveBuffer 兜底落盘与接入 `IngestConfig`；
  - 统一实时与历史导入 QA 的规范来源身份，防止重复 QA 干扰纠错定位。
- **多项目强隔离、统一防回声与权限加固**：
  - 新增零依赖 `v3core.anti_echo` 统一防回声引擎：覆盖宿主召回横幅检测，未闭合标签 fail-closed 截断到文末，并在 `V3Core` / `serve.py` / `mcp_gateway` / `api_manage` / `store` / `write_tool` 全写入口拦截回声再写入（`ECHO_RECAPTURE_REJECTED`）；
  - 补齐 `session` 级记录跨项目/跨 Agent 的对称归属校验（`session_scope_sql_predicate`）；
  - 封堵 scoped 调用方访问 `topic_timeline` / `handbook` / `MOC`、共享 checkpoint 以及旧版 `delete_card` 兜底路径的越权口子，并修复 `v3_update(action="delete")` 强制显式 `yes=True` 确认；
  - 强化 MCP 锁定 `session_id` 冲突拒绝、`serve.py` 本地 HTTP Bridge 的 Host/Origin 校验、`revision_guard` 实质引文与 fail-closed scope 门槛；
  - 归档/纠错/主题纠错提交后联动清理召回缓存并请求派生重建，合并主题前（及事务内）拦截已失效源主题（`ERR_SOURCE_TOPIC_INVALIDATED`）；任务交接过滤已验证或过期的 checkpoint 字段。
- **高并发稳定性、宿主稳健性与全局日志脱敏**：
  - `recall_pool` 新增单飞快照刷新（`_SnapshotInFlight` + 单调 `write_seq`/`invalidation_epoch`）、单次租约压制读取、共享 `TopicRecall.match`、`deadline` 全链路传播；向量召回省掉多余事务并在超时时非阻塞关闭后台线程池、通过回调安全释放预留名额；`PgPool` 释放/销毁连接移出条件锁；
  - `v3core.serve` 新增 64 并发上限（503）、10 秒 socket 超时（408）与两阶段优雅排空；`mcp_http` 新增 32 并发上限（503）与严格 chunked/Content-Length 超时读取（408/413/400），损坏本地 checkpoint 记录容错跳过；
  - `v3hermes` 加固生命周期防死锁、延迟释放与冷启动预算扣除；`pi-adapter` 与 `dsh-adapter` 握手期前置拦截不支持 `capabilities.scopes` 的服务端，并将 5xx 与读体超时统一归类为传输错误以触发退避和重连；
  - 新增集中式 `format_safe_exception`、`sanitize_traceback`、`mask_home_paths` 与 `RedactingLogFilter`，覆盖 20 个核心模块防止密钥、DSN 与 OS 用户名泄漏到日志或错误响应。
- **跨平台 CI 与 PG16 端到端验收**：
  - 新增 6 阶段真实 PG16+pgvector 全生命周期端到端测试（实时写入、历史导入、纠错、归档、重建、重启）；
  - CI 工作流补充 `main` 分支 push 触发且不互相取消，Linux/PG16/Node、Windows、macOS 全平台打包与冒烟测试全绿。

## [4.26.1] - 2026-12-23

- **Streamable HTTP MCP Gateway 传输与多宿主共享大脑（零新核心依赖）**：
  - 新增 `v3core.mcp_http`（纯标准库 `ThreadingHTTPServer` + `yaml`），在 `v4.26.0` `MCPGateway` 内核上提供 MCP Streamable HTTP（`2025-03-26` / `2025-06-18`）端点 `POST /mcp`、`DELETE /mcp` 与脱敏 `GET /health`；支持单实例常驻共享 `V3Core` 与 `PgPool`，供 Codex / Claude Code / Antigravity / Cursor 等多客户端并发接入。
  - **Bearer Token → 服务端锁定身份绑定**：新增 `MCPTokenRegistry`（SHA-256 摘要 + `hmac.compare_digest` 常量时间比对，支持 `--tokens-file` JSON/YAML 与 `token_env`），每个 token 绑定独立的 `body_id` / `project_id` / `agent_id` / `permission_tier`；`read_only` token 在 `tools/list` 隐藏写工具且 `tools/call` 仍 fail-closed 拒绝；`Mcp-Session-Id` 绑定签发 token，跨 token 复用或 `DELETE` 返回 `403`。
  - **HTTP 安全护栏**：强制校验回环 `Host`、拒绝未授权浏览器 `Origin`、拒绝冲突的 `X-Hippocampus-Project` / `Harness` / `Agent` 请求头，并扩展 `v3-core mcp --transport http [--host] [--port] [--tokens-file] [--token-env] [--ready-json]`；同步刷新 `docs/STATUS.md` 与 `docs/FUTURE-UNIVERSAL-MCP-GATEWAY.md`。

## [4.26.0] - 2026-12-23

- **聚焦型 Scoped MCP Gateway 内核（`stdio` 阶段 1）**：
  - 新增传输无关的 `v3core.mcp_gateway` 内核，向现代 MCP 客户端暴露 7 个强类型聚焦工具（`memory_recall`、`memory_remember`、`memory_correct`、`memory_checkpoint`、`memory_handoff`、`memory_timeline`、`memory_status`），替代旧版 13 工具超大并集参数签名；保留 `--legacy-tools` 兼容模式（`read_only` 下禁用）。
  - **服务端强制身份与三级权限**：支持通过 CLI/环境变量锁定 `--harness` / `--machine`（合成 `body_id = <harness>@<machine>`）、`--project`、`--agent`、`--session` 与 `--tier`（`read_only` / `scoped_write` / `full`）；拒绝工具参数中伪造身份或权限字段（`SCOPE_OWNERSHIP_CONFLICT`），并校验与 profile 配置不冲突。
  - **严格 `4.25.1` 隔离与防回声信封**：`scoped` 调用方不可读取或修改 `default` 历史无 `scope` 主动记忆、跨项目记忆及跨项目检查点；`memory_recall` / `memory_handoff` / `memory_checkpoint(get)` 输出携带只读 `<!-- hippocampus:recalled_memory ... -->` 防回声信封，`memory_remember` / `memory_correct` 拒绝回声再写入（`ECHO_RECAPTURE_REJECTED`），`memory_checkpoint(save)` 自动剥离内嵌信封并附带告警。
  - **修复 `recall_pool._active_memory_reader_for` 连接池透传**：将注入 `PgPool` / `DeadlinePoolView` 的 `PgEmbedStore.pool` 正确透传给 `ActiveMemoryReader(pool=..., pg=...)`，避免在池化模式下仍回退到 `open_side_connection()` 创建未池化连接。

## [4.25.1] - 2026-12-23

- **历史无 `scope` 主动记忆严格归属原 `default`（不隐式暴露给 `scoped` 读者）**：
  - `active_memory_store._read_scope_filter` 与 `qa_scope_sql_filter` 对齐：无 `project_id`/`agent_id`/`session_id` 的 `unscoped`（`default`）读者继续可见自己的历史无 `scope` 主动记忆与显式 `scope='global'` 记录；带 `project_id`/`agent_id`/`session_id` 的 `scoped` 读者不再隐式继承缺少 `provenance.scope` 的历史行，仅可见显式 `scope='global'` 或自身作用域行。
  - `evidence_selection.PgBoundedComplementProvider._fetch_related_memories` 同步对缺少 `provenance.scope` 的关联主动记忆返回 `memory_scope=None`，防止通过 M2 1 跳补全旁路泄漏给 `scoped` 读者。
- **修复 `v3_health` 读取 `V3Config.rerank` 漏读**：`tools.health` 现优先读取 `cfg.rerank`（再兼容 `cfg.storage.rerank`），确保 `default` 等 `unscoped` profile 下 `checks.scope.rollout_readiness.rerank_configured` 如实反映配置状态。

## [4.25.0] - 2026-12-23

- **Scoped 多项目 / 多 Agent 灰度就绪与连续性闭环（零新 PG DDL）**：
  - `V3Core.build_memory_context` 的 `scoped` 分支新增同作用域 `SessionCheckpoint` 连续性注入、session 级去重、预算扣减，以及召回超时时向检查点降级保底（不泄漏全局 `identity_block.md` / `situation_overview.md`）；修复 `save_session_checkpoint` / `get_latest_session_checkpoint` 对 `dict` 配置 `body.project_id` / `body.agent_id` 的读取。
  - `qa_scope_sql_filter` 对受限 scoped 读者改用索引友好的等值谓词以命中 `qa_pairs_scope_project_idx` / `qa_pairs_scope_agent_idx`；`_search_scoped_qa_vector` 在真实 PostgreSQL 游标下使用 `WITH scoped_candidates AS MATERIALIZED (...)` 预过滤，消除低选择率项目在全局 IVFFLAT 下的召回塌陷；`_scoped_qa_invalidation_clause` 新增 30 秒 TTL DSN 缓存。
  - `v3_health` 的 `checks.scope` 新增 `rollout_readiness` 诊断面（检查 `m1_scope_columns_missing`、`scoped_qa_recall_disabled`、`rerank_blocked_by_allowed_scopes`）；新增只读命令行 `hippocampus doctor --scope [--json] [--profiles-dir ...] [--dsn ...]`，用于多 profile 共享库混合模式检查（脱敏不输出密钥）。
- **生产运行时加固**：
  - `runtime_integrity.discovery._mtime_of_tree` 仅统计源码/资源文件最大 mtime，排除 `__pycache__`/`.pyc`，消除进程首次导入写入字节码导致的假 `stale_process=True` 告警；
  - `PgPool` 新增 `max_idle_age`（默认 `300.0` 秒），在 `lease()` 借出前驱逐超龄闲置物理连接并暴露 `stats()["evicted_idle"]`，降低跨夜半开死连接触发 OS TCP 超时尖峰的概率。

## [4.24.2] - 2026-12-23

- **收紧 `doctor --runtime` 父子进程边界发现**：
  - `_role_for_cmdline` 与 `_is_doctor_or_probe_cmdline` 不再误过滤 Hermes `python -I -c ... runpy ... 'gateway', 'run'` 重启动子进程（仅排除 `doctor` / `--runtime` / `v3core.cli` / `__probe_json__` / `pytest`）；
  - `_discover_child_python_processes` 改为最多 2 跳的有界 BFS，跳过 shell 进程（`cmd` / `powershell` / `pwsh` / `bash` / `sh` 等）并在找到首个 Python worker 后停止向下递归，彻底避免将工作进程派生的终端工具 Python 子进程误判为 `RUNTIME_RELEASE_MISMATCH`。

## [4.24.1] - 2026-12-22

- **修复 `doctor --runtime` 父子双进程漏检**：`runtime_integrity.contract` 在发现无 `v3core` 的 `gateway`/`serve` 父 launcher 时，现会递归追踪其加载 `v3core` 的 Python 子工作进程并补全其所在 generation site-packages 视图；仅当子进程完成验证且存在时才在最终进程列表中折叠父 launcher（并在 `details.delegated_launchers` 记录委派关系），否则保持 fail-closed，子进程的 mismatch/shadowed/editable 告警也绝不屏蔽。
- **`build_memory_context` 超时基础层保底降级**：`MemoryInjector.build_context` 在首轮或 query recall 阶段触发 `PrefetchDeadlineExceeded` 时，若已构建非空基础层（`identity` / `situation` / `checkpoint`），改为降级交付基础层并记录 `timed_out=true` + `timeout_context` 到 `delivery_baseline`，避免冷启动外部 embed 抖动导致单轮上下文退化成 0 字；若基础层也为空则保持原样抛出异常并回滚 session 去重状态。

## [4.24.0] - 2026-12-22

- **召回延迟优化（零新 DDL、语义等价）**：
  - `PgEmbedStore.search_effective`（混合路径）将 `ORDER BY embedding <=> ... LIMIT %s` 下推到 `yin_paragraphs` 与 `observation_notes` 两个 `UNION ALL` 分支，避免全表向量距离排序；
  - `recall_pool` 的 `observation_notes` 路径改用 `recent_days` CTE 先定位最近 N 个有向量的日期再做 `DISTINCT ON` 排序，并新增 `to_regclass('observation_embedding_chunks')` 的 30 秒 TTL 缓存（mock 游标旁路）；
  - `qa_snapshot` 新增按词增量缓存（`term_cache`）与单次 `scan_rows` 扫描，增量加载 `qa_pairs` 时保留已缓存词项仅补扫新增尾部行；
  - 当 `PgPool` 具备并发预留配额（`try_reserve_workers >= 2`）时，`recall_pool` 将 `message`、`effective`、`yin`、`observation_notes` 与主线程 `explicit`/`topic`/`qa_pairs` 向量检索并发重叠执行，并在单条租约内复用 `yin` 与 `observation_notes` 连接。
- **M2 Shadow 与配置可观测性**：`DeliveryReceipt` / `DeliveryBaselineTracker.summary()` 新增零 PII 的 `m2_shadow` 聚合字段（`changed_count`、`deduped_total`、`stale_suppressed_total`、`window_rescued_total` 等）；`v3_health` 新增 `checks.m2` 开关状态回报，方便在 `default` profile 上开启 `m2_shadow_mode` 与 `crl_shadow_only` 灰度观测。

## [4.23.7] - 2026-12-22

- **消除 `ts:<ISO>|user` 幽灵空答案 QA 与 Topic V2 900s 假性卡顿**：修复上一轮已结束的 `(U_k, A_k)` 在下一轮重序列化去掉 `_row_id` 后，`A_k` 被 `4.23.6` 拦截而 `U_k` 退化成 `ts:<ISO>|user` 仍开启空 `pending` 并刷出重复空答案 `qa_pairs`（进而触发 `topic_v2` 900 秒 grace-window 暂停等待）的问题。`V3Core.sync_turn` 现对已有对应 provider-ID 用户行的 `ts:`/`fb:` 影子 user 统一判重跳过（含跨重启只读 PG 核对 `PgEmbedStore.has_reliable_user_message`），同时保留纯 `ts:` 宿主与合法重复提问语义。
- **`data_hygiene` 影子空 QA 告警可见性**：`v3core.data_hygiene` 新增对 `ts:`/`fb:` 前缀空答案 `qa_pairs`（同会话已存在同题非空规范 QA）的 `warn` 级探针（`empty_answer_qa:fallback_shadow=<N>`），避免被 `recent_empty_with_stream_assistant=0` 掩盖。

## [4.23.6] - 2026-12-21

- **4 层 `fb:assistant|` 影子去重（跨轮锚点漂移 / 跨边界 / 跨重启 PG 校验）**：修复生产环境下「规范数字 `event_id` 行先落库、下一轮开始时才补写无元数据 `fb:assistant|...` 复本」且伴随 user 锚点丢失/漂移或进程重启时 `c093995` 漏拦的问题。新增只读 `PgEmbedStore.has_reliable_assistant_content` 与 `V3Core.sync_turn` 的 4 层去重（同锚点、`user_content` 摘要、同会话已见过段、跨重启 PG 核对），同时保持合法跨轮同文案（如多轮 `"OK"`）不被误杀。
- **隔离验收 PG Lease 适配器优化**：`eval.review_acceptance_harness` 在 `--real-llm` 模式下将 `PgEmbedStore.lease` 适配为 `PgLease` 形态，消除 `observer.recall_for_new_session` 的无害 `_GeneratorContextManager` 警告。

## [4.23.5] - 2026-12-21

- **修复 `delivery_baseline` 追踪构造**：`V3Core.build_memory_context` 改为通过 `delivery_baseline.create_delivery_trace` 构造完整的零 PII `QueryContext` / `QueryPlan`，使 `admitted_layers`、`admitted_source_ids` 与 `delivered_unit_count` 真实落盘不再为空。
- **修复 6 场景验收 `--real-llm` 网关适配**：`eval.review_acceptance_harness._real_llm_factory` 改用 `topic_v2.make_gateway_llm_fn(cfg)`，并在 `--real-llm` 模式下连接且校验隔离回环 PG 库（拒绝 `5433` 与 `v3embeddings`）。
- **加固 `--offline` 离线隔离**：在离线自检中提供完整内存 PG/游标桩并阻断 `psycopg2.connect`，确保在 pytest 外运行也不连接默认数据库或触发假 `suppression_sidecar_degraded`。

## [4.23.4] - 2026-12-21

- **`fb:assistant|` 逆序晋升与空白规范化去重**：修复 `sync_turn` 在 Turn N 先收到无 `_row_id`/timestamp 的助手回复（`fb:assistant|...`）、Turn N+1 再收到带持久化数字 `_row_id` 的同一回复时重复写入 `conversation_stream` 的问题。支持在 `LiveBuffer` 落盘前与 `PgEmbedStore` 落库后按所属 user 锚点窗口原位晋升为规范 `event_id`（不改正文），并防止 `pending["a"]` 与 `_late_merge_into_qa` 双拼同一答案。
- **零 PII 记忆投递基线可观测性**：新增 `v3core.delivery_baseline`，在 `V3Core.build_memory_context` 与 `MemoryInjector.build_context` 中记录脱敏投递回执（入围层级、source_id、截断/预算丢弃原因、派生挂起状态、超时与耗时，零 query/正文 PII），并通过 `v3_get(target="delivery_baseline")` 与 `v3_health`（`checks.delivery_baseline`）只读暴露。
- **6 场景隔离验收脚本**：新增 `eval.review_acceptance_harness`（支持 `--offline` CI 自检与 `--real-llm` 隔离临时库验收，内置 fail-closed 生产库/profile 防护栏），覆盖确立决定、仅建议未采纳、明确改口与派生暂停/E1 重建闭环、按日期换方案、未完成任务与有效偏好分离、以及长文尾部约束完整投递。

## [4.23.3] - 2026-12-21

- Topic V2 只允许用户明确确认、且能核对到新结论的变更退役旧主张。先解析替换目标，再校验 QA ID 与写入时间；待确认候选保留供审阅，不进入当前结论、向量索引与 E1。旧候选投影在召回时隔离，随后由 Topic V2 重新投影。
- 手工更正默认不把旧 QA 接到新主张上；旧证据作为历史保留，不影响同一 QA 真正支持的其他活跃主张。
- E1 重建不再把失效印中的无依据段落直接送回合成；保留仍有效且经核对的引用。派生重建请求持久化、使用代际回执防止错清新请求，失败后按尝试次数退避。
- M5：新增可选跨宿主受管回填，支持独立控制连接、持久断点、前台让路和无正文状态回执。参见[操作手册](docs/M5-MANAGED-BACKFILL.zh-CN.md)。

## [4.23.2] - 2026-12-20

- 派生层更正传播、依赖版本暂停注入与按需重算闭环：
  - **Topic claim 退役/删除下游传播**：`derived_invalidation.propagate_topic_claim_invalidations` 在 `topic_v2._sync_dossiers_to_pg_claims` 与 `v3_topic_correct(action="correct_claim"/"delete")` 提交时，通过 `observation_notes.source_qa_range @> qa_id::bigint` 结构化写入 `derived_memory_invalidations`（`canonical_qa_id=NULL` 不误伤同 QA 下的其他活跃主张），同时保留所有历史文本与记录不变。
  - **Observer 与 E1 输入隔离**：`observer.py`、`e1.py` 及 `e1._select_latest_observer_note` 统一通过 `derived_suppression.select_admissible_observer_note` 沿 `prev_id` 跳过已失效的观察者印，`observer._recall_candidates` 与 `e1.synthesize_yin` 的主题/态势查询过滤已失效 `topic`，`observer._filter_identity_layer_for_observer` 在进 prompt 前剔除 `y_*.md` 中的失效主张。
  - **无引用旧印段与全链路查询抑制**：`yin_revisions.filter_recalled` 对无 `【依据:R...】` 的旧印段增加显式 `yin_paragraph` 失效 ID、`<!-- premise: topic/... -->` 及失效截止时间过滤；`pg_store.search_effective`、`yin_pool.search_yin`、`recall_pool`（`observation_notes` 主路径与子块路径）及 `topic_recall.chain_recall` 均在注入前剔除已失效派生内容。
  - **文件型派生产物版本化依赖清单与按需重算**：新增零 DDL 的 `derived_dependency.py`（原子写入 `derived_context_deps.json`）；`V3Core._compress_yin_to_identity` 与 `_read_situation_overview` 在读侧与缓存命中前校验依赖新鲜度，依赖失效时立即暂停注入、清缓存并唤醒 `E1Scheduler.wake_for_rebuild()` 在单飞锁与冷却保护下按需重算，同时完整保留历史文件。

## [4.23.1] - 2026-12-20

- 确定性契约与只读诊断加固：
  - **Observer / Topic V2 / Health 同源作用域过滤**：`observer.py` 实际 QA 批次拉取与 `recall_for_new_session` 动态尾巴、`topic_v2.py` 初始水位与 `backlog` 统计、以及 `v3_health` 的 Observer backlog 检查均统一复用 `qa_scope_sql_filter(None)`，避免无作用域主链路读取隔离作用域的 `qa_pairs`。
  - **Topic V2 `evolve` / `correct` 统一修订门槛与手工更正来源区分**：`TopicConsolidatorV2.consolidate_qa_stream` 将 `revision_guard.verify_revision_proposal` 接入主整理循环并统一时钟/QA ID 非回退校验，拦截假设/试探、无依据幻觉与无用户原话支撑的 `evolve` 退役；目标歧义但有依据的新提案保留为 `kind="candidate"`，旧主张保持有效。`v3_topic_correct(action="correct_claim")` 新增可选 `source_qa_id` / `evidence_qa_ids` 明确绑定来源，并在回执中显式区分 `explicit_source_qa` 与 `inherited_from_superseded_claim`。
  - **`task_handoff` 语义分离与降级透出**：将可见的 `explicit_memories` 归入 `relevant_background`（`authoritative_for_task_progress=False`），不再冒充当前任务的 `verified_progress`；同时在 `TaskHandoffPacket` 与 `format_handoff_block` 中显式暴露 `task_events_status`、`task_events_degraded` 与 `task_events_error`。
  - **`doctor --static` 诊断拆解**：`_plugin_yaml_text` 改用分发元数据与 `find_spec` 直接读取 `v3hermes/plugin.yaml`，不再因缺少宿主 `agent.memory_provider` 模块而误报 `plugin.yaml not packaged`，并分别报告 `resource_present`、`host_importable` 与 `provider_loaded`。

## [4.23.0] - 2026-12-17

- 作用域隔离兜底加固、CRL Shadow 可观测性与 `handoff` 工具接入（Sprint 2）：
  - 在 `PrefetchConfig` 补齐 `crl_mode`（默认 `event_driven`）与 `crl_shadow_only`（默认 `false`）配置持久化与校验，`V3Core.evaluate_crl_event` / `get_crl_status` / `v3_get(target="crl_status", session_id="*")` 统一接入无 PII 的进程级 `CRLTelemetry`。
  - 修复已配置作用域 profile 下工具层省略 `scope` 时可能退回 `global`、以及 `v3_search` 误走无作用域 `TopicRecall` 的旁路风险；统一由 `resolve_scoped_write_scope` 兜底归属到 `project`/`agent`/`session`，并在 `V3Core.search_cards`、`V3CoreMemoryRetriever.recall`、`serve._handle_tool`、`V3HermesProvider.handle_tool_call` 中强制沿用 `ReadContext`。
  - 在 `v3_get` 暴露 `target="handoff"`（跨会话/跨宿主任务接手包，带 `SCOPE_OWNERSHIP_CONFLICT` 校验），并在 `v3_health` 新增只读信息探针 `checks.scope`（作用域模式、E1 暂停状态、PG scope 列就绪度）与 `checks.crl`。
  - 新增多 profile 作用域隔离与 CRL Shadow 灰度指南：[docs/SCOPE-AND-CRL-ROLLOUT.zh-CN.md](docs/SCOPE-AND-CRL-ROLLOUT.zh-CN.md)。

## [4.22.1] - 2026-12-17

- 召回尾延迟优化（Sprint 1B）：
  - 在 `V3Core.prefetch` / `V3Core.prefetch_to_context_block` 与 `recall_pool` 中通过 `AsyncQueryEmbed` 将 `call_query_embedding` HTTP 请求与关键词召回通道并行重叠，并在 `recall_latency.stages.embed_ms` 中记录真实向量耗时。
  - 优化 `_qa_snapshot_load` 与 `_qa_snapshot_lookup_automaton`：预排序并缓存 `by_id` / `scan_rows`（单次 Aho-Corasick 扫描、按需记录 `per_row_hits` 并提前截断入围列表），与 `_qa_snapshot_lookup_nested` 保持逐项等价。
  - 为热路径 PG catalog 探测（`has_table_scope_columns` 与 `to_regclass('public.qa_embedding_chunks')`）增加 30s 进程内 TTL 缓存。

## [4.22.0] - 2026-12-17

- 新增只读语义数据体检探针 `v3core.data_hygiene.collect_data_hygiene` 并接入 `v3_health`（`checks.data_hygiene` 与 `data_hygiene_degraded`），主动识别“存在未合并回复的空答案 QA”“`fb:assistant` 重复占比过高”“未来时间戳 `yin`”“`topic_v2` 滞后与死信”四类静默异常，同时避免把未获回复的用户连发误报为故障。
- 向量召回路径（`recall_pool` 与 `_search_scoped_qa_vector`）显式过滤空字符串/纯空白 `answer` 的 `qa_pairs` 记录，避免无答案条目占用向量 top-k 槽位；关键词召回路径保持既有语义不变。

## [4.21.3] - 2026-12-16

- 修复 `e1._write_yin_pg` 写入 `public.yin` 与 `public.yin_history` 时直接传入无时区本地 `datetime.now()` 导致 UTC PostgreSQL 会话把本地时间当 UTC 存储（偏移 +8 小时）的问题：写入前统一将 `created_at` 归一化为 UTC-aware `datetime`，本地 `y_*.md` 文件名与 prompt 人类可读时间保持不变。
- 在 `v3-core/pyproject.toml` 将 `tokenizers` 上限约束为 `>=0.20.0,<1.0.0`（规避 `tokenizers 1.0.0` 移除 `Tokenizer.encode`/`no_truncation`/`no_padding` 的破坏性变更），并加固 `embed_chunks._c_wrapper_call` 的回退与错误包装。

## [4.21.2] - 2026-12-15

- 抑制 `V3Core.sync_turn` 中同一对话段内无 `id`/无 `timestamp` 的 `assistant` 影分身副本（`fb:assistant|...`）重复落库与双拼进 `qa_pairs`：当同宿主、同结构锚点下已存在带可靠身份的同文本 `assistant` 回复时，将退化指纹副本判为 `duplicate` 跳过，同时保留无可靠身份宿主与跨轮相同短回复的正常入库。

## [4.21.1] - 2026-12-15

- 修复真实宿主（如 `host="hermes"`）发送无 `turn_id` 的消息时，`qa_pairing_decision` 因未感知已开 `pending` 提问而将首条 `assistant` 回复判为 `skip`、导致在 `LiveBuffer` 异步落库前写入空答案 `qa_pairs` 的缺陷（`qa_pairing_decision` 新增向后兼容参数 `pending_has_question`，并在 `V3Core.sync_turn` 实宿主路径增加结构锚点一致性校验）。

## [4.21.0] - 2026-12-13

- 停用 4.18 的常住地、工作地、编辑器、浏览器和回复语言特判。普通对话仍按通用流程整理和召回。旧卡、QA 和时间线保留，旧画像退出 E1 的新证据、卡片预览和态势输入。已引用这类修订的判断会失效。不会修改 `USER.md`。
- 新增 [Hermes 成对回放](src/v3-core/eval/continuity/README.md)。12 对合成历史可分别比较插件版本，或在同一候选版本下比较只用问答、加主题卡、加印和两者同用的实际注入。
- [旧主题卡收到后来的用户重申](docs/YIN-REVISIONS.zh-CN.md) 可按新修订交给印。发言时间与早期引文分开核验。同一会话内的相同发言只选一份，助手重复回答不增加用户证据。保留原卡及全部证据关系，无新增数据库结构。
- 新增[跨会话对照回放](docs/evaluation/yin-continuity.zh-CN.md)，比较四组实际渲染的召回上下文，支持导出盲测题和独立评分。印引导查证仅用于离线实验。

## [4.20.0] - 2026-12-13

- [旧主题卡的用户原话](docs/YIN-REVISIONS.zh-CN.md) 仅在同一主题的条目、QA 与原始用户消息能唯一核对时，向主印提供带时间的历史引文。当前主题时间线和只读审计区分历史引文与正式证据。取消来源后，依赖这份引文的判断会在召回时被过滤。
- 修复新增结论因短语相同而把证据挂到带条件的旧结论上。只有唯一的完整匹配才能追加来源。相对 4.19.0 无新增数据库结构，无需人工回填。

## [4.19.0] - 2026-12-12

- [主题卡修订与印](docs/YIN-REVISIONS.zh-CN.md) 新增可选 PostgreSQL 修订表。主印按完整结论和来源读取更正，在版本提交时确认本批输入。模型引用可回查，已标注的失效判断会在印召回时按行过滤。旧卡的历史依据不会自动推测。
- 已有安装需要执行增量升级才能启用修订表。配置项目或 agent 作用域的 profile 暂停生成共享印。态势生成修复时间字段处理，区分读取失败和空集。Observer 膨胀日志改为实际字数。

## [4.12.2] - 2026-12-10

### 行为收敛：巩固路径默认关闭自动 `effective_at` 抽取（`topic_v2.auto_effective_at: false`，零 DDL）

- **新增布尔开关 `topic_v2.auto_effective_at`（默认 `False`，`v3core.config_model` / `topic_v2` / `__init__` / `topic_maintain_tool`）**：
  - 严格限定为布尔值（非法或枚举字符串 fail-closed 回落 `False`），覆盖 `V3Core.consolidate_topics_v2()`、`handle_v3_topic_maintain()` 与 `v3core.topic_v2` CLI 全入口；
  - 默认 `off` 时，巩固写入路径（`_distill_with_llm()` 与 `_distill_deterministic()`）完全跳过 `extract_explicit_effective_at()` 全文/Q+A 扫描与 LLM `effective_at` 字段解析，结论 `effective_at` 恒为 `NULL`（`""`）。
- **人工通道保持不变**：`v3_topic_correct(effective_at=...)` 与 `python -m v3core.topic_v2 --backfill-effective-at`（依然依赖 `extract_explicit_effective_at()`，**必须先 `--dry-run` 人工审核再 `--apply`**）继续按原契约工作。
- **21 条对抗样本与默认关闭行为冻结进 CI（`test_v411_temporal_intelligence_and_compaction.py` / `test_topic_v2_pg_integration.py`）**：用 `xfail(strict=True)` 钉住开着模式下已暴露的 7 类自然语言漏网与 9 组已拦截负样本 + 5 组正样本，并新增默认 `off` 下写入 `0` 条 `effective_at` 的端到端断言。
- **后续若需复活自动写入**：仅限显式配置开关 + `extract_explicit_effective_at` 引入原文逐字引用锚定与仅限 `claim_text`（禁用 Q+A 全文扫描）两项硬约束后再评估开启。

## [4.12.1] - 2026-12-10

### 修复：屏蔽标识符、否定提示词与代码段内的 `effective_at` 误抽取（零 DDL）

- **`extract_explicit_effective_at` 防误触加固（`v3core.topic_v2`）**：在定位时间戳与生效提示词前，通过 `_mask_non_effective_spans()` 等长遮罩围栏/行内代码块、snake_case 标识符（如 `effective_at`、`effective_at_count`）与 `basis="effective"` 键值、以及否定提示词（`未生效`、`尚未启用`、`not effective` 等），防止验收报告与元文本中的日期被误判为事实生效时间；正样本提取不受影响，同时作用于 Phase 1 LLM 写入、确定性提炼与 `backfill`。

## [4.12.0] - 2026-12-09

### 架构升级：PG `topic_claims` 单一权威、跨端严格写锁与记录时间线分离（含 PR #98、PR #99）

- **PG 已提交 claim 为每个主题的唯一权威（`v3core.topic_v2`）**：由 `_load_writer_dossiers()` 取代 4.11.3 的合并逻辑。本地 `topic_v2_dossiers.json` 不再对已有 PG 结构化结论的主题投票，也不会自动插回 PG 中不存在的孤立档案（保留原文件并上报 `mirror_status=unmatched_legacy_mirror_preserved`）；数据库探测/读取异常直接 fail-closed，不再静默视为空表。
- **跨端写入严格串行化（`v3core.memory_scope` / `topic_v2` / `topic_correct`）**：新增 `pg_advisory_lock(..., strict=True)`，将增量巩固、膨胀压缩与手动 `v3_topic_correct` 串行在同一 PostgreSQL advisory lock 上（并发冲突直接返回可重试的 busy 结果，不落半截状态）。
- **事实生效时间与系统记录时间分离（`schema/topic_claims.sql` / `v3core.topic_v2` / `api_get`）**：
  - **含增量 DDL**：为 `public.topic_claims` 新增可空列 `recorded_superseded_at` 与 `recorded_payload_at`（运行期带列探测与 `42703` 兼容，但请先跑 `upgrade --apply` 并同步升级共享同一数据库的所有写入进程）；
  - `v3_get(target="topic_timeline")` 在 `as_of + basis="effective"` 下支持 `known_at` 知识截止时间参数，严格按当时已记录状态评估；非 `topic_timeline` 或空值传入 `known_at` 返回 `INVALID_REQUEST`。

## [4.11.3] - 2026-12-09

### 修复：PG 权威档案加载（消除本地 JSON 脑裂）、`historical` 词距放宽与连续 QA 游标收敛（含 PR #96）

- **根治 `topic_v2_dossiers.json` 与 PG `public.topic_claims` 脑裂（`v3core.topic_v2`）**：`_consolidate_pg_incremental_locked()` 在 `topic_claims` 表可用时始终优先以 PG 为唯一真相源重建活跃主题档案，本地 `topic_v2_dossiers.json` 仅作纯镜像及未迁移主题的增量兜底，彻底杜绝 PG 中已清理的 `effective_at` 或已压缩的 claim 被旧本地 JSON 覆写复活。
- **放宽 `historical` 意图正则词距（`v3core.claim_recall`）**：`_HISTORICAL_INTENT_RE` 支持 `以前/之前/曾经…为什么/被证伪/放弃` 之间夹带 0–16 字主题定语（如「以前 stream-up 方案为什么被证伪」），不再误判为 `normal`。
- **增量巩固 QA 游标严格按已收敛前缀推进（`v3core.topic_v2`，PR #96）**：按 `source_id` 升序处理增量批次并仅推进连续已收敛前缀，修复倒填时间戳或毒丸进死信后跳过未尝试 QA 的边界缺陷。

## [4.11.2] - 2026-12-09

### 修复：封死 LLM 写入侧 `effective_at` 误抽取，并对齐 `v3_get(target="prefetch")` 与 `v3_prefetch` 车道

- **`effective_at` 全链路依据校验与参数时间戳屏蔽（`v3core.topic_v2`）**：
  - `_normalize_effective_at()` 新增未来日期 fail-closed 拦截；
  - `extract_explicit_effective_at()` 显式屏蔽 `as_of=`、`from_ts=`、`to_ts=`、`updated_at=`、`created_at=`、`timestamp=` 等参数/日志前缀，且要求裸 ISO 时间戳与独立日期在紧邻上下文（±24 字）内出现明确的生效/切换提示词；
  - Phase 1 LLM 写入路径不再直接信任模型吐出的 `"effective_at"`，必须经过 `extract_explicit_effective_at` 独立印证与未来日期守卫。
- **对齐 `v3_get(target="prefetch")` 与 `v3_prefetch`（`v3core.topic_recall` / `v3core.tools`）**：
  - `TopicRecall.enrich_matches_with_claims()` 接入 `classify_temporal_intent()`、`historical` 模式 `superseded_claims` 召回与配额预留；
  - `handle_v3_prefetch()`（`v3_get(target="prefetch", format="json")`）接入 `enrich_matches_with_claims()` 并透出 `temporal_intent`、`active_claims`、`superseded_claims` 与完整 1200 字内 `content`。

## [4.11.1] - 2026-12-08

### 修复：`historical` 历史演变配额预留、`prefetch` JSON 时序字段透出、`latest` 正则补全与未来日期守卫

- **`historical` 渲染配额预留（`v3core.claim_recall`）**：`format_claim_enriched_topic_content()` 在存在 `superseded_claims` 时优先预留 `max(420, 42%)` 字符给 `历史演变 (Superseded):`，剩余空间再填充 `核心结论 (Active Claims):`，并在 `enrich_topic_hits_with_claims()` 中收紧 `historical` 模式下的 active 预算，彻底解决高密度主题（如 16 active / 8 superseded）在 `max_chars=1200` 下历史段被截没的问题。
- **`prefetch` JSON 透出结构化时序字段（`v3core.__init__`）**：`V3Core.prefetch()` 返回字典在保留原有 5 字段的同时，对经过 claim 富化或带时序意图的命中增量透出 `temporal_intent`、`active_claims`、`superseded_claims` 与完整 1200 字内 `content`，无需 side-channel 即可直接读取完整历史演变。
- **补全 `latest` 意图正则（`v3core.claim_recall`）**：`_LATEST_INTENT_RE` 支持 `最新的…方案/决定/状态/版本/配置/策略` 等带「的」与定语的问法（如「最新的召回方案是什么」）。
- **收紧 `effective_at` 抽取与回填未来日期守卫（`v3core.topic_v2`）**：移除 `_EFF_ZH_DATE_CUE_RE` 中表示到期/截止语义的「截至」，并为 `extract_explicit_effective_at()` / `backfill_claims_effective_at()` 增加默认拒绝未来日期（`> max(anchor_ts, now) + 1 天`）的 fail-closed 守卫。

## [4.11.0] - 2026-12-08

### 新增与优化：Topic V2 `effective_at` 自动抽取/回填、时序意图路由、膨胀主题压缩与生命周期闭环（零 DDL）

- **Topic V2 `effective_at` 自动抽取与回填（`v3core.topic_v2`）**：Phase 1 prompt、LLM 解析器与离线确定性抽取新增 `effective_at` 提取，仅在对话或文本明确出现具体生效日期或锚定 QA 时间戳的「从今天起 / 即日起 / effective immediately」提示时写入（绝不臆造，未知保持 `NULL`），并在 `evolve`/`correct` 替换旧 claim 时完整保留原 `effective_at`；新增 `backfill_claims_effective_at` 与 CLI `v3-core topics-v2 --backfill-effective-at [--apply]`。
- **主召回时序意图自动路由（`v3core.claim_recall`）**：新增零 LLM 轻量分类器 `classify_temporal_intent`（`normal` / `latest` / `time_range` / `historical`）；`latest` 强化最新有效 claim 排序，`time_range` 按 `effective_at` 区间加减权并修复同分时间戳平局排序，`historical` 仅在明确追溯原因时于独立的 `历史演变 (Superseded):` 段展示 `superseded` claims 与 `supersede_reason`，保持 `normal`/`latest` 下 `stale_claim_leak_rate == 0.0`。
- **膨胀主题去重压缩（`v3core.topic_v2`）**：新增幂等、默认 dry-run 的 `compact_bloated_topics` 与 CLI `v3-core topics-v2 --compact [--apply] [--bloat-threshold N]`；在 PG advisory lock 与单事务内将高度重复的 active claims 标记为 `status='superseded'`（`supersede_reason='compacted_duplicate'`、`replaced_by_claim_id`）并迁移 `topic_claim_evidence`，数字差异条款（如端口/版本号）严格隔离不误合并、零物理删除。
- **健康检查探针真实信号（`v3core.tools.health`）**：`_select_probe_query()` 在已建库时优先从 `topics.title` 或 `explicit_memories.content` 采样真实词条（空库回退 `"health check"`），并输出 `probe_query`、`probe_source` 与 `lease_probe_ok`，保留全部既有契约。
- **`rerank.top_n` 可配（`v3core.config_model` / `v3core.config` / `v3core.__init__`）**：新增 `RerankConfig.top_n`（默认 `30`），贯通 `from_legacy_dict`、`validate_config` 与 `V3Core.prefetch` / `prefetch_to_context_block` / `search_cards` 调用链。
- **Session Checkpoints 全生命周期管理（`v3core.session_checkpoint` / `v3core.tools.api_get` / `v3core.tools.api_manage`）**：扩展 `list_checkpoints` 支持跨会话（`session_id="*"`）与 scope 过滤，新增 `delete_checkpoint` 与 `prune_checkpoints`（`keep_last_n` / `max_age_days`、默认 `dry_run=True`，双写同步清理 PG 与本地 JSON），并接入 `v3_get(target="checkpoints")`、`v3_manage(action="checkpoint_delete" | "checkpoint_prune")` 及 `python -m v3core.session_checkpoint` CLI。

## [4.10.0] - 2026-12-08

### 优化：QA 向量 CTE 索引下推、HTTP Keep-Alive、热身 25s/Skip 语义与自检 Lease 解包修复

- **QA + Chunk 向量检索索引下推（`v3core.recall_pool`）**：将 `qa_pairs UNION ALL qa_embedding_chunks` 改写为每路先按 `ORDER BY embedding <=> %s::vector LIMIT _per_leg_limit` 下推的 `qa_base` + `chunk_top` CTE，避免两张表全量扫描与 ~2 万行全文 `GROUP BY`，显著压降 `vector_ms`。
- **Embedding / Rerank 线程局部 HTTP Keep-Alive（`v3core.embedding` / `v3core.rerank`）**：复用线程局部 `requests.Session` 消除每次召回的重复 TCP/TLS 握手开销，同时保持对 `requests.post` monkeypatch 单测的 100% 兼容。
- **热身默认预算升至 `25.0s` 与 `stage_skips` 语义（`v3core._deadline` / `v3core.__init__`）**：`DEFAULT_WARMUP_BUDGET_SECONDS` 从 `15.0` 提至 `25.0`，使 Stage 5 在 `yield` 后仍有充裕预算；各阶段捕获 `PrefetchDeadlineExceeded` 时记录为 `stage_skips`（`INFO` 日志），不再污染 `stage_errors`（`errors=0`）。
- **修复健康自检 `_BorrowedPgLease` 解包（`v3core.active_memory_store`）**：`_PgStoreLeaseAdapter.__init__` 在 `ctx.__enter__()` 返回带 `.connection` 但无 `.cursor` 的 lease 包装器（如 `tools/health.py` 的 `_BorrowedPgLease`）时自动解包到底层 DBAPI 连接，消除 `v3_health` 下的 `search_keyword SQL failed: '_BorrowedPgLease' object has no attribute 'cursor'`。

## [4.9.1] - 2026-12-08

### 修复：热身让路用户首轮、连接池等归还与 `keyword_ms` 增量快照压降

- **连接池等归还替代 `physical connection admission` 自杀（`v3core.pg_pool`）**：`PgPool.lease()` 在 `idle=0` 且剩余预算 `<= connect_timeout` 时，若池中已有在用/在建连接（`in_use > 0` 或 `creating > 0`），改为等待先归还的空闲连接复用，避免抢占建连槽位后直接报错丢召回。
- **后台热身礼让用户首轮 + 阶段 `WARNING` 诊断（`v3core.__init__`）**：`V3Core.build_memory_context()` 与用户 `prefetch()` 标记 `_user_recall_priority()`，`warmup_recall_paths()` 按池余量（`pool_max >= 3` 时最多 2 条，否则 1 条）顺序借还、每个阶段前检查并在用户召回活跃时主动让路；新增 `warm_topic_snapshot`、Stage 5 改走 `fast_lane=True`、所有阶段异常升级为 `WARNING` 并记录到 `report["stage_errors"]`。
- **QA 快照增量追平与短查询复用（`v3core.recall_pool`）**：`_qa_snapshot_load()` 在 `new_count > old_count` 且 `new_max_id > old_max_id` 时走 `WHERE id > last_max_id` 增量追加（删行/异常自动回退全量），不再每多聊一轮就全表重拉；当池上 QA snapshot 已预热时，1–4 词短查询直接复用内存 QA + Topic 快照，消除 3.3s PG `ILIKE` 扫描瓶颈。

## [4.9.0] - 2026-12-08

### 新增：Claim 级结构化主题召回与量化评测闭环

- **Claim 级结构化主题召回（`v3core.claim_recall`）**：新增 `prefetch.claim_aware_topic_recall`（默认 `true`），在 `recall_pool()` 与 `TopicRecall.enrich_matches_with_claims()` 命中主题后，批量检索 `public.topic_claims (status='active')` 与 `topic_claim_evidence`，按词法重叠、CJK bigram、证据数与时间线索（`effective_at`）精选核心结论并附带 `#qa_id` 溯源，彻底排除 `superseded`/`retracted` 过期结论泄露。
- **量化 A/B 评测基准与未覆盖 E2E 闭环**：新增 `eval.locomo_recall_v2.benchmark_v490` 对比基线与 `claim_aware + fast_lane` 的事实召回率、过期泄露率、单位千字信息密度与延迟；在 `isolated-pg-topic-v2`（PG16）补齐多版本 `explicit_memories` M04-2 区间读、M03 经 `topic_claim_evidence` 抑制主题、`correct_claim + effective_at` 时间线与 `explicit_memories` 回填闭环测试。

## [4.8.0] - 2026-12-08

### 新增：召回分段耗时遥测、CRL 快车道与健康巡检清零

- **召回全链路分段遥测（`v3core.recall_telemetry`）**：`V3Core.prefetch()` 与 `recall_pool()` 新增无 PII 的阶段耗时环形缓冲记录（`total_ms`、`embed_ms`、`keyword_ms`、`vector_ms`、`topic_ms`、`yin_notes_ms`、`fusion_ms`、`rerank_ms`），并在 `v3_health` 暴露 `checks.recall_latency`（P50/P95/avg/max 与近期样本）。
- **Query 向量缓存空白归一 + CRL 快车道**：`call_query_embedding()` 归一化空白字符以提升对话内首轮 prefetch 与 CRL 中段回忆的缓存复用率；新增 `prefetch.crl_fast_lane`（默认 `true`），CRL 中段回忆默认跳过重 rerank 与慢速 yin/notes 路径，保留高速关键词/向量/Topic 矩阵召回与 Topic V2 新鲜度守卫。
- **历史健康告警与膨胀巡检清零**：修正 `DM01_topics` 与 `DM04_derived_last` 对 Topic V2 单写者时间戳（`topics.updated_at` / `topic_v2_state.updated_at`）的识别，消除长期假告警；`embedding_backfill` 接入 `explicit_memories` 官方回填表（对齐 `MW05` 修复命令提示）；新增只读 `inspect_topic_hygiene()` 与 `v3-core topics-v2 --hygiene` 巡检主题 claim 膨胀与 `effective_at` 覆盖率。
- **冷启动异步预热与注入预算可配**：`V3HermesProvider.initialize()` 释放锁后通过 `_spawn_background_job` 异步执行 `V3Core.warmup_recall_paths()`（并发预热 2 条 PG 连接消除 1.5s 建连准入悬崖、加载 `TopicRecallCache` 与 QA snapshot、预热 query embedding/rerank，不污染 `recall_telemetry` 与 `injection_dedupe`）；新增 `prefetch.internal_budget_seconds`（默认 `6.5`）、`prefetch.warmup_on_init`（默认 `true`）、`prefetch.warmup_budget_seconds`（默认 `15.0`）；超时日志升级为 `WARNING` 并附带 `session_id` 与 `context`。

## [4.7.0] - 2026-12-07

### 新增：阶段四 — Shared Brain + Local Bodies、可配置向量维度与跨平台打包

- **Shared Brain + Local Bodies (`v3core.memory_scope`)**：新增 `global` / `project` / `agent` / `session` 四级作用域与 `BodyIdentityConfig`，在 `ActiveMemoryWriter`（`create`/`correct`/`archive`）强制写入校验与跨 body 写保护（`SCOPE_OWNERSHIP_CONFLICT`），在 `ActiveMemoryReader` 与 `prefetch(read_context=...)` 支持按作用域过滤；`public.session_checkpoints` 增量扩展 `agent_id` / `project_id` / `scope` 支持跨设备 `project` 检查点交接；`topic_v2.consolidate_pg_incremental` 接入 PostgreSQL `pg_advisory_lock` 跨机串行化。
- **可配置向量维度 (`v3core.vector_dim`)**：`hippocampus bootstrap --embed-dim` 与 `bootstrap_alpha_db.py --embed-dim` 支持 `32..4096` 维（超过 pgvector 2000 维限制自动跳过 IVFFlat 索引）；`yin_pool` 动态建表适配配置维度；`doctor_full` 支持跨表向量维度一致性巡检。
- **跨平台打包与 CI**：新增 Linux / macOS 安装脚本 `install/install.sh` 与 `install/uninstall.sh`，在 `product-ci.yml` 新增 `ubuntu-latest` / `macos-latest` 跨平台 wheel 打包与 `doctor --static` 冒烟门禁。

## [4.6.1] - 2026-12-08

### 修复：CRL 生产超时预算可配置与跨调用状态持久化

- **CRL 召回预算可配置（默认 `8.0s`）与瞬时超时去重保护**：`RecallPolicy.budget_seconds` 默认从 `3.0s` 提升至 `8.0s`（对齐 `PREFETCH_EXTERNAL_TIMEOUT_SECONDS`），新增 `prefetch.crl_budget_seconds` 配置项与 `v3_manage(action="crl_evaluate")` / `POST /crl/evaluate` 的 `budget_seconds` 参数支持；`CognitiveRecallLoop.evaluate()` 改为仅在召回未超时/未报错后写入 `seen_event_ids`，避免瞬时 `retriever_timeout` 永久拉黑同一事件。
- **CRL 会话状态跨调用一致性**：统一 `V3Core.evaluate_crl_event()` 与 `V3Core.get_crl_status()` 的默认会话键（缺省 `session_id` 统一读写 `"__default__"`），并在 `V3HermesProvider.initialize()` / `handle_tool_call()` 中同步 `core._active_session_id`；`get_crl_status()` 与 `v3_get(target="crl_status")` 新增返回 `budget_seconds`、`seen_event_count` 与 `injected_fingerprint_count`。

## [4.6.0] - 2026-12-07

### 新增：阶段三 B — CRL 生产钩子、Session Checkpoint 与 Topic V2 评测基线就绪

- **Cognitive Recall Loop (`v3core.crl`)**：实现 7 类认知事件、零 LLM 工具/文本检测器与有界 fail-open 策略（单轮最多 2 次自动回忆、30s 冷却、`EXPLICIT_MEMORY_CUE` 直通、指纹去重与 `PrefetchDeadline` 预算），打通 `V3Core`、`V3HermesProvider.on_tool_result`、`v3_manage(action="crl_evaluate")`、`v3_get(target="crl_status")` 与 HTTP Bridge `POST /crl/evaluate`。
- **Session Checkpoints (`v3core.session_checkpoint`)**：新增增量 `public.session_checkpoints` DDL 与本地原子 JSON 双写存储；`on_pre_compress` 在保持 v1 契约的同时持久化任务断点；`MemoryInjector` 支持按 `checkpoint_id` 去重并跨 `parent_session_id` 续接；暴露 `v3_manage(action="checkpoint")`、`v3_get(target="checkpoint")`、`GET/POST /checkpoints` 与 `python -m v3core.session_checkpoint` CLI。
- **LoCoMo 评测 Bootstrap 同步**：`eval/locomo_recall_v2/lab.py` 自动展开全部 `ALPHA_BOOTSTRAP_INCLUDE` sidecar（含 `topic_claims.effective_at`、`memory_relations`、`derived_memory_invalidations` 与 `session_checkpoints`）。

## [4.5.0] - 2026-12-07

### 新增：阶段三 A — M04-2 时间区间查询与 Topic V2 轻量时序语义（`effective_at`）

- **M04-2 区间轨迹查询（`from_ts` / `to_ts`）**：`ActiveMemoryReader.read_version()` 与 `v3_get(target="memory" | "hm")` 支持成对传入带时区的 `from_ts` / `to_ts`（与 `basis="recorded" | "effective"`），在单次 `REPEATABLE READ` 快照内返回 `[from_ts, to_ts]` 区间上的有序状态片段 `segments` 与转换列表 `transitions`；区间早于链首返回 `NO_VERSION_IN_INTERVAL`，缺失相关 `effective_at` 仍严格返回 `EFFECTIVE_TIME_INDETERMINATE`。
- **Topic V2 `topic_claims.effective_at` 与时间线查询**：`public.topic_claims` 增量新增可空列 `effective_at`（`TopicClaim` / `SupersededClaim` 同步持久化），`v3_topic_correct` 支持声明 `effective_at`；新增 `query_topic_claims_timeline()`、`v3_get(target="topic_timeline")` 及 `v3-core topics-v2 --timeline`，支持按 `as_of` 或 `[from_ts, to_ts]`（`recorded` / `effective`）回溯主题 claim 演进。

## [4.4.1] - 2026-12-06

### 新增：阶段二收口 — `assistant_deliveries` 官方向量回填与健康巡检可见性

- **`assistant_deliveries` 幂等回填与模型指纹对齐**：`v3core.tools.embedding_backfill` 接入 `assistant_deliveries`（`str(content).strip()[:2000]` 与写入路径严格一致，失败账本按 `source_id` 闭环），新增 `--reembed-mismatched` 参数与 `assistant_delivery.backfill_delivery_embeddings()` 编程入口。
- **健康巡检可见性**：`v3_health` 新增 `checks.assistant_deliveries`（统计 `missing_embedding` 与 `mismatched_model`），`hippocampus health --json` 新增只读 `DM06_assistant_deliveries` 门禁并在 `diagnose()` 中映射 `DELIVERY_EMBEDDING_MISSING (repairable=True)`，消除历史空向量静默盲区。
- **文档与测试同步**：更新 `docs/STATUS.md`、`src/v3-core/docs/embedding-backfill-operator.md`，并将 backfill 契约门禁纳入 `product-ci`。

## [4.4.0] - 2026-12-06

### 新增：阶段二功能闭环与 `v3hermes` 冷启动召回加固

- **M03 失效传播打通 Topic V2 关系表**：`derived_invalidation._discover()` 在原有 `public.topic_entries` 之外，同步结构化检索 `public.topic_claim_evidence (WHERE qa_id = ANY(%s::bigint[]) AND relation = 'supports')`（缺表时按 `42P01` 优雅回落），使 M01/M02 纠偏自动压制受影响的 Topic V2 主题。
- **`v3_topic_correct` 毕业至 PG + Topic V2**：当 PG 可用时直写 `public.topics`、`public.topic_claims`、`public.topic_claim_evidence` 与 `topic_v2_dossiers.json` 并触发 `topic_recall` 缓存失效；新增 `action="correct_claim"` 支持显式替代或撤回单条 claim 并同步重算主题正文与向量（无 PG 配置的离线环境保留 SQLite 回落）。
- **`assistant_deliveries` 向量写入与向量召回**：`write_delivery()` / `rebuild_deliveries()` 支持按命名策略非阻塞补写 delivery 向量（`sync_turn` 传入 `embed_cfg`，幂等重放不重复请求 embedding）；新增 `vector_delivery_candidates()` 并接入 `recall_pool` 向量召回主链路。
- **`v3hermes` 冷启动 / 重绑期 `prefetch` 保护**：`V3HermesProvider` 新增 `_init_lock` 与 `_ensure_core_for_read()`，主上下文冷启动或并发 `initialize()` 期间不再静默跳过首轮 `prefetch`，非主上下文（如 `subagent`）降为 DEBUG 日志并补充清晰跳过原因诊断。

## [4.3.9] - 2026-12-06

### 修复：Topic V2 后台唤醒缺口、积压时长降级与 CLI `health --json` 接入

- **Worker 兜底轮询与写路径即时唤醒**：`_topic_v2_worker_loop` 新增周期性只读兜底轮询（默认 `60s`，可通过 `topic_v2.worker_poll_interval_s` 调整），在静默时段或跨进程写入时自动探测未处理 QA 与到期 `reprocess_qa_ids`；`V3Core.initialize()` 启动后台 worker；`_flush_pending_qa` 提交完整 QA 后立即唤醒 worker，消除安静时段卡顿。
- **积压时长（stale backlog）健康降级**：`_read_pg_topic_v2_state_summary()`、`inspect_dossiers_summary()` 与 `get_topic_v2_health_snapshot()` 新增 `oldest_backlog_at`、`backlog_age_s`、`backlog_stale_threshold_s`、`stale_backlog` 与 `degraded_reasons`；当 `backlog > 0` 持续超过阈值（默认 15 分钟 / `topic_v2.backlog_stale_minutes`）时自动将 `status` 降级为 `degraded`。
- **诚实的 `reset_worker` 与 `wake=True` 语义**：`v3_topic_maintain(dry_run=False)` 在 `reset_worker=False` 时不再擅自重置恢复预算（`worker_recovery_reset: false`），仅在无失败项且未暂停时唤醒 worker；`reset_worker=True` 时显式重置并传 `wake=True`；`retry_dead_letter_qas()` 与 `v3-core topics-v2 --retry-dead-letter` 新增 `wake=True` 与可选 `--run-now`。
- **`hippocampus health --json`（CLI）接入 `topic_v2`**：在 `HealthService.collect()` 中新增只读 `DM05_topic_v2` 检查项及 `HealthReport.topic_v2` / `derived_memory.topic_v2` 字段（严格遵循 `ADR-004` 与 SELECT-only 契约），并在 `diagnose()` 中映射 `TOPIC_V2_DEGRADED`。

## [4.3.8] - 2026-12-05

### 新增：Topic V2 运维可观测性、死信检查/重试 CLI 与健康面接入

- **Topic V2 健康快照与 `v3_health` 接入**：新增 `get_topic_v2_health_snapshot()` 与 `V3Core.get_topic_v2_status()`，并在 `v3_health` 中新增只读 `checks.topic_v2`（汇报 `status`、`claims_store`、水印 `last_qa_id`、`qa_head_id`、`backlog`、死信列表与计数、活跃 worker 状态及暂停原因，不改变既有 `healthy` 门禁语义）。
- **死信运维 CLI 与恢复入口**：`inspect_dossiers_summary()` 支持联合读取 PG `topic_v2_state` 与本地状态；新增 `retry_dead_letter_qas()` 以及 `v3-core topics-v2 --inspect-dead-letters` / `--retry-dead-letter <id...|all>`（支持 `--dry-run` / `--json`）；`v3_topic_maintain` 支持 `reset_worker=True` 并在非 `dry_run` 成功巩固后自动重置后台 worker 恢复预算。
- **CI 门禁补齐**：将 `test_livebuffer_semantic_dedupe.py` 与 `test_health_prefetch_selfcheck.py` 纳入 `product-ci.yml`。

### 含于本版的近期修复（4.3.1 – 4.3.7 / PR #71 – #79）

- **Topic V2 三层 PG 关系持久化与自动恢复**（PR #71–#72）：`topic_claims` / `topic_claim_evidence` / `topic_v2_state` 落库、全量召回水合、确定性毒丸死信隔离与有界 worker 恢复。
- **Phase 1 输出预算、截断与路由加固**（PR #73, #75, #78, #79）：默认 Phase 1 预算 8000 并接入 `V3Config.topic_v2`、覆盖 `/chat/completions` / `/responses` / `/messages` 截断判定及 `output_tokens_details`、持续截断有界死信隔离（`max_truncation_failures=6`）、`action=skip` 按权威消费、路由 embedding 窗口截断保护。
- **LiveBuffer 语义重复去重与多模型通道配置**（PR #74, #76, #77, #79）：`conversation_stream_semantic_uniq` 冲突直接 ack；`providers:` 配置面生效；Go chat 通道下 `deepseek` 家族（含带前缀模型名）正确下发 `thinking={"type":"disabled"}`；`model_params.resolve` 遵守 `warn=False` 并捕获 YAML 布尔误配。

---

## [4.3.0] - 2026-11-26

### 修：模型「写一半就停」，以及三处让不合格产出溜过去的校验漏子

**退化兜底**

`deepseek-v4.1-flash` 走 opencode-go 时，遇到特定输入会先烧一段思考、再自己吐结束符，
留下半截 JSON——服务端报 `completed`、`finish_reason=stop`，不是超时也不是预算打满。
实测同一提示词同一批问答：原样重发 3 次全断；把输入里的 `<` 垫开一格后 3 次全通。

现在判定退化后不再原样重试，直接换消毒过的输入重发；消毒痕迹按映射在写库前还原，
印记不进笔记。判定只看形状（半截 JSON / 提前收尾 / 逐字循环），内容质量仍归校验层。

**四条先前溜过去的**

- **省略不等于关思考**：请求里不带 `reasoning` 字段时，模型仍然产 163–278 token 思考；
  显式发 `"none"` 才是 0。现在通道支持 effort 且配置要求关思考时补 `"none"`。
  实测中位单轮 80s → 28s。
- **空壳输出**：模型偶尔把提示词里的格式样板原样吐回来（43 字）。旧校验只查「锚点越界」，
  不查「压根没有锚点」。现在无正文 / 无引用编号按失败批处理，不写库。
- **整篇抄上一版**：修复轮救不回来的「原样重发」以前照写。实测有两条与上一版分别只差
  3 字 / 2 字，而输入问答差异达 94% / 82%。现在按篇幅区分——只写本批变化的短版本
  （篇幅 < 上一版 80%）照写，整篇重发不写库、推进游标并记进 `repeat_skipped`。
- **锚点正则**：`[#25](https://.../pull/25)` 是正文里的超链接，不是问答锚点。旧正则
  把它算进去，实测 2 条只覆盖 10 条问答的正常笔记被判「锚点越界」。

### 验证

- 单元测试 25 条（本版新增 6 条）。
- Y400 全量回放 19,271 条问答 / 1,686 条笔记：覆盖 19,270 条（余 1 条为同一句问了两遍）、
  整篇重复 0、锚点越界 0、空壳 0、「字数 >8,000 且压缩比 >0.6」0 条。
- 生产库 637 条历史笔记在新校验下零误判。
- 关思考实测：单轮中位 80s → 28s；生产 11-26 03:15 真实调用 reasoning=0、33.5s、
  写出 5,777 字。

---

## [4.2.1] - 2026-11-23

### 修：切到 opencode-go 后 E1 报「不支持的 LLM provider」

`llm.py` 原本只有 minimax / openai 两条硬编码分支，配置换成 opencode-go 后
E1 合成、抽取、摘要这些不走观察者画像的调用直接失败。

现在 OpenCode 家族（含自定义同族名字）统一走通道画像：URL、会话头、UA、
输出字段名按画像给，responses 模式把多轮历史折进 `input`、system 走 `instructions`，
chat 模式保留原生 messages。其余 provider 行为不变。

验证：`tests/test_llm_opencode.py` 3 条 + 相关 364 passed / 5 skipped。

---

## [4.2.0] - 2026-11-23

### OpenCode Go / Zen 适配层

把这家中转自己的规矩集中到一处（`providers_opencode.py`），调用点不再判断模型名：

- **按模型选传输**：`gpt-*`/`grok-*`/`muse-spark` 走 `/responses`，
  `claude-*`/`minimax-*`/`qwen*`/`union-alpha` 走 Anthropic 线，其余走 `/chat/completions`；
- **端点与传输成对**：官方主机上路径段按 family 纠正（`/zen` vs `/zen/go`），anthropic 线去掉 `/v1`，
  其余补 `/v1`；自建代理端点一个字不改；
- **会话头自动补**：`x-opencode-session` 缺失即 400，现在画像里自动带；
- **模型 id 归一**：`opencode-go/xxx` 前缀在发请求前剥掉；
- **错误翻译**：400 MissingSessionID / 401 模型不支持 / 403 免费档 都翻成人话再报。

配置上 `providers.<name>` 可以留空（family 名或 opencode.ai 端点即可识别），
显式写的 `api_mode` / `base_url` / `session_header` 一律优先。

DEFAULT_SUPPORTS 按传输给出（responses 支持 json_schema 等），显式 `supports:` 覆盖。

---

## [4.1.0] - 2026-11-22

### 代理身份（记忆插件作为 agent 向 provider 自报身份）

OpenCode Go 的文档要求客户端「每个会话发一个稳定的 session id」并「用自己的
User-Agent，而不是通用 SDK 或 HTTP 库的名字」。历史实现两条都不合规，且都不报错：

- `_session_affinity_id` 把 pid 写进会话 id → 进程重启即「新会话」，后端亲和与提示词缓存全丢；
- 请求从未设置 User-Agent，出去是 `python-requests/x.y`。

改动：

- 新增 `agent_identity`：安装首次运行生成安装 id 落盘（`agent_session.json`），
  会话 id = 安装 id + 当天日期 —— 同日恒定（重启/升级不变），跨天换新；
- `providers`：`ProviderProfile` 增加 `user_agent` / `client_headers`，`build_headers` 必发 UA，
  默认 `hippocampus-memory/<version>`，可由 `providers.<name>.user_agent` 覆盖；
- `observer`：会话 id 改走 `agent_identity`，不再含进程号；`observer.session_id` 可显式钉死。

未改提示词、模型、数据结构。

---

## [4.0.9] - 2026-11-22

### 有界重试（长请求被掐断不再整批作废）

- `call_m3` 对**瞬态失败**重试：连接中断 / 超时 / 408·425·429·5xx，默认 3 次、指数退避（2s→4s，上限 30s），
  服务端给 `Retry-After` 时听它的。
- 配置/鉴权/结构类 4xx（400/401/403/404/422）一次都不重试——重试它们只是把错误拖长。
- 可配：`observer.retry_attempts` / `observer.retry_backoff_s`。
- 实测依据：500 条问答样本跑批时 23 发请求有 6 发被掐断（`Max retries exceeded`），
  手工补跑三发内全部救回；接上重试后同类失败不再丢批。

## [4.0.8] - 2026-11-22

### 多模型适配（换模型/换通道不再改代码）

- 新增 `providers.py`：通道画像（`chat_completions` / `responses` / `anthropic_messages`），
  按 `config.yaml` 的 `providers:` 段解析端点、鉴权头、输出上限字段名、支持的能力，
  并把三家响应统一折成 `{text, reasoning, usage, finish_reason}`。
- `models:` 段新增 `provider` 绑定：换模型只改配置两行；未声明的端点保持历史形状并给一次 WARNING。
- `observer.call_m3` 改走画像；通道能强制 `json_schema` 时自动带 `OBSERVER_RESPONSE_SCHEMA`，
  不支持的通道（如 MiniMax）行为完全不变。
- 真实 canary（OpenCode Go `/responses` + strict schema，9 条真实 QA）：70.2s，
  印 3,173 字，归属/状态零缺失，3 个主题动作。

### 调研结论（写入文档，避免再踩）

- DeepSeek 官方 `chat/completions` 的 `response_format: json_schema` 返回 400；
  `json_object` 可解析但字段不强制。
- DeepSeek 官方与 OpenCode Go 的 `/responses` + `text.format.json_schema` 均**真正强制**；
  OpenCode Go 的 `chat/completions` 也强制。

## [4.0.7] - 2026-11-21

### 修复：回放模式取批排序与游标同维度

- 4.0.6 修好区间界之后暴露出上一层问题：取批按 `timestamp`、游标按 `id`，回放库里两者不同步，30 条的批次会横跨几千个 id，`max(id)` 把游标一口气推到底，中间大量 QA 从未被观察，却表现为"跑完了"。
- 新增 `_qa_batch_order_clause(cfg)`：`debounce_minutes` **显式** <= 0（回放标识）时 `ORDER BY id ASC`；缺键或生产默认值仍按 `timestamp ASC NULLS LAST, id ASC`，不改变生产的时间序语义。
- 回归测试覆盖回放/生产两种排序，以及"缺键按生产走"的边界。

## [4.0.6] - 2026-11-21

### 修复：批次区间界取 min/max（回放/重导场景下的静默停摆）

- `_observe_worker` 用 `qa_ids[0], qa_ids[-1]` 当区间界。取批按 `timestamp` 排、游标与 `source_qa_range` 按 `id`，增量库里同步，**回放或按时间序重导时两者不同步**，首尾相减得到反向区间 → 每轮写 `observation_notes` 都抛 `range lower bound must be less than or equal to range upper bound`，游标停在原地，日志持续刷同一条错误。
- 现场表现最容易误判为成功：全量重放跑到 80%（15,537/19,330 条 QA）后每轮都"正常返回"，游标不动，没有任何数据错误。
- 改为 `_qa_range_bounds(qa_ids)` 取 min/max，并为它加回归测试（乱序、单条、空批、以及"不许改回列表首尾"的 AST 断言）。

## [4.0.5] - 2026-11-20

### Observer 证据归属与状态的遵从性修复

- `[建议]` 只描述「还没发生的事」：已落地的执行结果不再被降级成提案。已实施但看不出发起者的条目改为不写归属标记并括注「归属未见记录」；归属可从上版印沿用，不因本轮只见执行结果而重新判成 `[建议]`。
- 「关键决策」与「进行中状态」两节每条都必须带状态词。原规则留了「写不准就省」的口子，实测出现过整节 0/10 条带状态词；现在该要求在节定义与格式示例里各写一遍，只保留纯背景描述可省。
- 真实数据对照（两组各 30 条生产 QA，同模型、同上一版印）：决策节归属 0/4、0/4 → 7/7、7/7；决策节状态词 0/4、0/4 → 7/7、7/7；进行中状态词 0/4、0/8 → 10/10、12/12；「已完成却标建议」1 → 0。
- 提示词改动不涉及 schema，历史 `observation_notes` 保持原样。

## [4.0.4] — Observer says who decided what, and models become config

> **Scope:** one round of "read the real source, fix the real defect". Prompt-shaped
> changes only where a real corpus showed the failure; no new tables, no new engine.

### Observer: evidence attribution and work status

- Every section carries a one-line definition again (the v4 prompt diet had removed
  them, leaving section names only). Measured on 617 production notes: of 2,905
  「关键决策」 bullets only 15.4% were recognisably a user decision, 217 carried
  「尚未/计划」, and 533 of 2,585 「进行中状态」 bullets were finished work.
- Decision/progress bullets carry `[用户]` / `[建议]` / `[共同]` (uncertainty may only
  be `[建议]`), and `〔已实施〕〔已验证〕〔计划中〕〔未完成〕〔已推翻〕` sits next to the
  conclusion. Status is decided by the current QA only — it is never inherited from
  the previous note.
- Corrections inside one batch are written `原为 X → 改为 Y`, keeping the superseded
  value in the same line instead of appending a second "fact".
- One-off task parameters are not promoted to long-term preferences; an explicit
  「我不喜欢这种写法」/「别再默认开思考」 is a preference without needing a keyword.
- `new_facts` (the layer that becomes topics.body / topic_entries) carries the same
  attribution, and E1 compression is told to preserve the markers.

### Models: request shape is configuration

- New `v3core/model_params.py`: built-in table + user `models:` section, longest
  prefix match, vendor-namespace tolerant (`MiniMax/MiniMax-M3.1` and bare `M3.1`
  still resolve), one WARNING per undeclared model, `v3-core config validate`
  lists them.
- `reasoning_effort` is configurable per model and overridable per consumer
  (`llm.reasoning_effort` / `observer.reasoning_effort`); `null`/`omit` means "do not
  send the field". `llm.py` only applies an effort that was explicitly configured —
  E1/extract run at a 131k budget and have no quality evidence for a global downgrade.
- A missing model is a configuration error that stops the round without touching
  adaptive batch state, failed-segment counters or the cursor.

### Packaging

- The packaged DDL now carries `conversation_stream.session_source` in both
  `alpha_bootstrap.sql` and `upgrade_v0_2.sql`. `importers._RAW_DEDUPE_SQL_F2`
  INSERTs that column, so a wheel install previously failed on first import while a
  hand-migrated production database hid it.
- `task_events.sql` / `session_policies.sql` ship with the package (the runtime tells
  users to execute them).
- `tests/test_schema_packaged_parity.py` pins "every column the importer writes must be
  creatable from the packaged bootstrap".
- Packaging tests now derive the expected version from `pyproject.toml` instead of
  hardcoding it, and `plugin.yaml` / docs pins are back in sync.

## [4.0.2] — one runtime schema contract, and an upgrade gate that cannot be bypassed

> **Scope:** the 2026-10-19 existing-install compatibility incident. The engine
> wrote a column the database never had; the diagnostics said everything was
> fine. No recall/QA/observer behaviour changes.

### Fixed
- **One schema contract.** `v3core/schema_contract.py` derives tables, columns,
  indexes and ledger versions from the packaged DDL, and the upgrader, `doctor`,
  `health`, `v3_status` and the runtime write gate all read it. Before, each of
  the four kept its own hand-written list; the writer's list had
  `qa_pairs.merged_event_ids`, the doctor's and health's did not.
- **The upgrade path can deliver what the writer needs.** `upgrade_v0_2.sql` now
  adds `qa_pairs.chars`, includes `embedding_failures.sql`, and records `v0.4`
  in the ledger only after the whole script commits.
- **`doctor` fails on drift it used to call healthy.** A missing column or a
  ledger behind the installed contract is `fail`, not `ok`.
- **`health` checks columns, not just table names.** New `ST06_schema_columns`;
  `ST03` compares against every required ledger version.
- **The runtime refuses a write it cannot store — cheaply.** `_flush_pending_qa`
  probes before embedding (no wasted provider call, no attempt-counter bump),
  leaves the pending marker in place, and logs one actionable line instead of
  126 identical `42703` errors.
- **A structural quarantine is no longer terminal.** Markers poisoned by
  `UndefinedColumn`/`UndefinedTable` are revived once the contract probes clean;
  a missing column is our fault, not the user's data.

### Not changed
- Recall, prefetch, topic cards, observer notes, M03/M04 semantics and the tool
  surface. The gate only blocks writes the database provably cannot accept.

---

## [4.0.1] — MCP SDK demoted to an optional extra

> **Scope:** one compatibility defect found while preparing Hippocampus for
> Hermes v0.22.2. No memory behaviour changes.

### Fixed
- **`v3-core` no longer declares the MCP SDK as a core requirement.** Only the
  standalone stdio server (`v3-core mcp`) imports it, and it uses the FastMCP
  1.x API; every other install of the engine carried a `mcp<2` pin for nothing.
  Hermes v0.22.2 pins `mcp==2.0.0`, so the plugin's dependency member was
  unsatisfiable inside the plugin manager's workspace and the plugin was
  disabled at admission. The SDK now lives in the `mcp` extra
  (`pip install 'v3-core[mcp]'`) for the dedicated stdio environment.
- The server's own import error now names that extra instead of asking the
  operator to install a bare pin.
- `v3-hermes-plugin` requires `v3-core>=4.0.1` so a fixed plugin cannot be
  paired with a core that still carries the old core-level pin.

### Not changed
- Decode/recall/QA/observer/RRF paths, M03 and M04 semantics, and the tool
  surface. The stdio server still exposes the same 13 tools when the extra is
  installed.

---

## [0.2.5] — tool-level profile scoping completed

> **Scope:** finish what 0.2.4 started. 0.2.4 fixed the *dispatch* layer; this
> patch fixes the *leaf* helpers, so a non-default profile no longer reads or
> writes default-profile data through any tool.

### Fixed
- **Tool helpers that ignored the booted profile.** Sites that resolved the
  default profile on their own: `HandbookManager()` ×7 (handbook paths in
  `v3_get`/`hm_status`/`hm_handbook_*`), `resolve_config("default")` in
  affinity, `_resolve_paths()` in organize, and `_resolve_data_dir()` /
  `resolve_config()` in the topic create/edit/correct paths (sqlite under the
  default base). `v3core/_tool_scope.py` binds the booted config for one tool call
  (`handle_tool_call` is the choke point for HTTP `/tool`, stdio MCP, and the
  in-process provider); `config._resolve_data_dir()` honours the bound scope
  when the caller passes none, and every other site prefers the bound scope
  with `resolve_config()` kept as the legacy fallback for direct calls.

### Tests
- `tests/test_b02_tool_scope_completion.py` (RED first, then GREEN): scope
  reaches the sqlite root / `DeepStore` / `HandbookManager` / organize paths;
  scope never leaks past the call; unscoped legacy calls still resolve default.

## [0.2.4] — B02 MCP prerequisite fixes

> **Scope:** make the existing v3-core stdio MCP path usable from a clean install.
> This is not a DSH adapter, not automatic recording/injection, and not a production
> deployment.

### Fixed
- Declare the official MCP SDK as `mcp>=1.0,<2`; the server uses the FastMCP 1.x
  API and a clean wheel install must not require a manual dependency repair.
- Preserve the selected profile/config through HTTP `/tool` and stdio MCP dispatch;
  non-default profiles no longer silently fall back to the default database.
- Make `v3_get(target=hm, source_id=...)` read active-memory ids returned by
  `v3_search` from `explicit_memories`, completing the search → source-read path.

### Added
- B02 TOOL-support contract and scope: `docs/B02-DSH-TOOL-SUPPORT.md`.
- Regression coverage for packaged MCP dependencies, profile scoping, and active-memory
  source reads.

### Not changed
- No database schema, production data, gateway process, automatic recording, or
  automatic recall injection.

---

## [0.2.3] — B01 minimal host contract + fresh-database bootstrap fix

> **Scope:** transport/identity/host-contract work. Not deployed to production;
> no schema change; no new model calls.
>
> **Fix fresh-database bootstrap ordering for `observation_embedding_chunks`.**
> A brand-new database could not be initialised at all from the installed wheel
> (`UndefinedTable: relation "public.observation_notes" does not exist`) because
> the long-observation sidecar was spliced before its FK target existed. This is
> a first-install hotfix, not a feature release.

### Fixed
- **Fresh-database bootstrap (`FRESH_DB_BOOTSTRAP_DEPENDENCY_ORDER`, P1 install blocker).**
  `hippocampus bootstrap` on an empty PostgreSQL+pgvector failed with
  `UndefinedTable: relation "public.observation_notes" does not exist` and rolled the whole
  transaction back, so a brand-new install ended up with no schema. The
  `observation_embedding_chunks.sql` include marker now sits after the `observation_notes`
  block in both artifact copies (repo-root canonical + packaged). Ordering only — no schema,
  FK or migration change. Guard: `tests/test_bootstrap_dependency_order.py` validates the FK
  creation order of the *expanded* packaged SQL, and
  `eval/fresh_bootstrap_e2e.py` proves the whole packaged path (clean wheel → fresh venv →
  fresh DB → bootstrap #1 → bootstrap #2) with `fallback_used=false`.
- **Post-restart duplicate QA (`EVENT_INGEST_CORRECTNESS_DEPENDS_ON_EPHEMERAL_PROCESS_STATE`).**
  Derived QA identity embedded `q_turn = context.turn`, an in-process counter that resets on a
  fresh Core, so a re-sent event after a restart produced a second `qa_pairs` row. Event
  ingestion now reports a per-event status and an already-known identity (durable **or** pending)
  is a `duplicate` for which QA derivation is skipped.
- **`/events` could not report a failed write.** The endpoint always answered `{"ok": true}`
  because `sync_turn` returned `None`. It now answers `accepted` / `duplicate` /
  `retryable` / `failed` with `event_id`, `host` and (when known) `source_id`; a refused durable
  write returns HTTP 503 with `ok=false` instead of pretending the event was remembered.
- **Cross-host identity collision.** Identical native session/event ids coming from two hosts were
  treated as one identity (in-process cursor and QA identity were host-blind). Identity is now
  `(host, session_id, event_id)`; legacy callers keep the historical template byte-for-byte.
- **Turn-blind pairing.** An answer arriving with a turn id that disagrees with the open question
  used to be appended to it. Pairing now holds instead of guessing (the raw event is still kept).

### Added
- `v3core.bridge_contract` — single truth for event identity, ingest status semantics, ACK mapping
  and `get_bridge_capabilities()` (bridge protocol `b01.1`), shared by HTTP `/health`,
  MCP `v3_health`, the stdio startup handshake and the serve ready event.
- `v3-core serve --port 0` now reports the **actually bound** port, and `--ready-json` prints one
  deterministic ready event (host, real port, pid, protocol/core version, capabilities).
  `SIGTERM` goes through the same graceful path as Ctrl-C (stop accepting → `core.shutdown()`).
- Event payloads carry optional `host` / `project_id` / `agent_id` / `parent_event_id` /
  `branch_id` provenance (G4 keeps identity available; X03 semantics are explicitly NOT claimed).

### Changed
- `msg_buffer` is bounded (32 sessions / 500 events per session / 6h idle TTL) and is documented as
  a performance optimisation only — durable identity on disk is what makes ingestion correct.
- `LiveBuffer` gained `event_status()` and a host-scoped accepted-tombstone path; `enqueue`'s
  existing True/False/None contract is unchanged.

### Known limitations (explicit)
- The crash window where the source is durable but QA was never derived is skipped rather than
  guessed (recovery path: the existing mapper backfill).
- Outbox replay stays at-least-once for `conversation_stream` (see `docs/B01-FINDINGS.md` F2).
- Packaged `hippocampus bootstrap` fails on a brand-new database (F1, not fixed here).
- No cross-host concurrent shared memory, permission isolation or conflict resolution — that is X03.

## [0.2.2] — unified baseline (A01 + A02), production canary closed

> **Scope of this entry:** the unified baseline (`integration/global-baseline-v1`) that
> merges the embedding-reliability recovery line with the runtime-integrity line and fixes
> the query path (A02). It **is deployed** to the production Hermes runtime (canary closed
> 2026-09-27, gateway 3772/5252 → 5420/17068) and is published as tag `v0.2.2`. The
> packaged version string stays `4.0.0`; the last published entry before this one is
> `0.1-alpha` below, with `v0.2`/`v0.2.1` as the intermediate tags.

### Added

- Runtime integrity / deployment identity surface: `hippocampus doctor --runtime
  --wheel <whl>` (content fingerprints of the live process environment),
  `install --plan`, `uninstall --plan`, plus the read-only `reliability`
  diagnose/repair command group. See `docs/RUNTIME-INTEGRITY.md` and
  `docs/reliability/`.

### Changed

- `README.md` install walkthrough now documents the runtime-integrity step that
  the packaged code implements.
- `README.md` bootstrap row and `docs/INSTALL.md` `doctor --static` contract now
  state the actual packaged SQL set: five artifacts, three bootstrap include
  markers, and a nine-table bootstrap schema (six core tables plus
  `explicit_memories` and the two derived-index sidecars).

### Query path (A02) — the fix this release exists for

- **Cold queries now reach the semantic lane.** `search_cards` no longer pre-checks its own
  `_EMBED_CACHE` membership before embedding; `cache=True` owns the reuse. Failure keeps the public
  path's degradation (`ValueError` / `PrefetchDeadlineExceeded` re-raise, otherwise keyword-only).
- **One token-safe query embedding seam.** `embed_chunks.prepare_query_embedding_text()` +
  `embedding.call_query_embedding()`: a query that already fits is returned byte-for-byte; a query past
  the provider window is reduced head 60% / tail 40% by tokenizer offsets with a single `\n` join and a
  deterministic shrink, so no query can hand an over-window payload to the embedding provider. Durable
  source text is never capped by this path.
- Production canary evidence: 16 frozen Q01 cases executed against the installed candidate — cold
  `+1` provider call, hot `+0`, a 17 013-token query reduced to a 7 678-token provider payload, short
  query byte-identical, failure degradation intact. See `CURRENT.md` §A03.

### Documentation

- `docs/GLOBAL-BASELINE.md` — the single capability matrix for this baseline
  (what is included, what is deliberately not, with evidence and known limits).

## [0.1-alpha] — First Public Technical Preview

> **Scope of this entry:** Hippocampus v0.1-alpha is the first public
> technical preview. It carries the additive schema artifacts, the
> explicit bootstrap CLI, and the documented supported surface below.
> The release is intentionally not a stable production release; see
> [`docs/PUBLIC_ALPHA_SUPPORTED_SURFACE.md`](docs/PUBLIC_ALPHA_SUPPORTED_SURFACE.md)
> and [`docs/KNOWN-LIMITATIONS.md`](docs/KNOWN-LIMITATIONS.md) for the
> evidence boundary and non-claims.

### Added

- New user-facing docs at the repo root and under `docs/`:
  `README.md` (front door rewritten for the alpha), `docs/INSTALL.md`,
  `docs/CONFIGURATION.md`, `docs/BACKUP-RESTORE.md`,
  `docs/PRIVACY-DATA-FLOW.md`,
  `docs/PUBLIC_ALPHA_SUPPORTED_SURFACE.md`,
  `docs/ARCHITECTURE-OVERVIEW.md`, `docs/KNOWN-LIMITATIONS.md`,
  `docs/RELEASE-CHECKLIST.md`, plus root `CONTRIBUTING.md`,
  `SECURITY.md`, and `CHANGELOG.md`.
- Starter config templates under `examples/`:
  `examples/config.example.yaml` and `examples/.env.example`. **All
  values are placeholders.**
- Explicit "first-screen" framing of what the alpha is, who it's for,
  what's supported, and what's experimental — replacing the previous
  product framing in `src/v3-core/README.md` and the wizard-centric
  framing in `src/v3-hermes-plugin/README.md`.
- Explicit documentation that **DB bootstrap is a command**, not an
  automatic first-run step: trial users run
  `src/v3-core/scripts/bootstrap_alpha_db.py` against their disposable
  PG before the first write. See
  [`docs/INSTALL.md`](docs/INSTALL.md) § 6.
- Explicit documentation that **the engine config `basePath` /
  data root is required**, not derived: trial users must set the
  **top-level `basePath`** key in `config.yaml` to the absolute
  profile directory; the engine does NOT auto-create the directory
  and does NOT expand `~` on Windows. The legacy/internal
  `Path.home() / ".v3-core" / ...` last-resort branch in the
  resolver is documented as an implementation detail, not a
  recommended contract.
- Explicit documentation that **Hermes is a host dependency** for
  `v3-hermes-plugin`: the plugin is a thin adapter and the
  end-to-end hook contract requires a working Hermes Agent host.

### Additive schema, scripts, and tooling (not in the original base)

The release adds the following **additive** artifacts, separate from
the engine source itself. None of them are auto-invoked by
`v3core.active_memory_store`; each is operator-callable.

- `src/v3-core/schema/alpha_bootstrap.sql` — additive wrapper
  DDL that bundles the canonical
  `src/v3-core/schema/explicit_memories.sql` artifact with the alpha
  working set (`qa_pairs`, `conversation_stream`, `topics`,
  `topic_entries`, `observation_notes`, `yin_paragraphs`) plus the
  `vector` extension. Idempotent (`IF NOT EXISTS` /
  `ADD COLUMN IF NOT EXISTS`).
- `src/v3-core/scripts/bootstrap_alpha_db.py` — single-entry CLI
  that applies the bootstrap SQL above. Refuses empty / production
  boundary DSNs by default; never hardcodes a password; emits
  machine-readable JSON status.
- `src/v3-core/scripts/backup_alpha.py` — alpha PostgreSQL
  backup helper. Stock `pg_dump` / `pg_restore` / `gzip` only;
  no auto-restore; refusal-list DSN policy mirrors
  `bootstrap_alpha_db.py`.
- `tools/build_public_export.py` — reproducible clean-history
  public-export builder. Reads a curated allowlist of relative
  paths from the source tree, copies them into a fresh output
  directory, writes two machine-verifiable manifests (tree +
  sha256), then initializes a brand-new Git repository with a
  single initial commit. Allowlist is mandatory; nothing outside
  the allowlist is exported.
- `tools/scan_release_tree.py` — local secret/privacy scanner for
  a release tree. Walks a directory, applies a curated set of
  pattern groups, and emits a machine-readable JSON report
  (including a `real_secret_count`). Values are redacted; no
  network calls.
- `tools/release.gitignore` — gitignore template for the
  clean-history export output directory.

### Release changes

- Reworked the first-screen README and the public-alpha documents so the
  supported surface, configuration, privacy, backup/restore, and known limits
  match the current tree.
- The candidate adds an additive, version-controlled PostgreSQL/pgvector bootstrap:
  `src/v3-core/schema/alpha_bootstrap.sql` plus the explicit
  `src/v3-core/scripts/bootstrap_alpha_db.py` entry point. It is not applied
  implicitly by runtime startup and does not recreate legacy tables.
- Added the standard `pg_dump` backup helper and focused bootstrap contract
  tests. The clean-history export builder and local secret scanner are private
  release-preparation tooling and are not part of the public export.
- The adapter exposes the existing 13 host tools; no new plugin tool was
  introduced.
- No production deployment, historical data migration, or production
  schema change is part of this release. Public publication is represented
  by the clean-history repository and the `v0.1-alpha` prerelease.

### Notes on env-var mapping

- The `V3CORE_PG_PASSWORD` env var is read by the engine runtime via
  `v3core.config._apply_pg_password_env` and is declared under
  `requires_env` in `src/v3-hermes-plugin/plugin.yaml`. This mapping
  is an engine-runtime feature predating this release; the change in
  this release is the docs + manifest declaration, not the engine
  resolution itself. Do not characterize this release as having
  *added* the env-var resolution.

### Evidence boundary

- Claims in the public documents are limited to the disposable Windows
  / Python 3.11 / pgvector evidence recorded for this release.
- The focused acceptance scope for this release is **191 passed**,
  run file-by-file to avoid known order contamination. Unsupported
  observer/LLM synthesis, host-networked providers, and historical
  evaluation paths remain labeled experimental, internal, legacy, or
  unknown.

### Not in this release

- No Recall V2, QueryPlan, temporal recall, multi-agent, multi-writer, or
  historical active-memory migration.
- No deletion of legacy subsystems or historical data is part of this
  release; the public tree is a separate allowlisted clean-history export.
- No package-index publication or production Hermes deployment. The GitHub
  prerelease is the public release channel for this technical preview.

### Known caveats

- The six source-ingest preservation files were re-validated
  independently on this HEAD to avoid known order contamination:
  `test_sync_turn_qa.py` (9), `test_sync_turn_timestamp_parse.py` (4),
  `test_live_buffer_pool_owner.py` (13),
  `test_compression_ingest_durability.py` (19),
  `test_pg_store_timestamp_normalization.py` (15), and
  `test_llm_observability.py` (12). The focused acceptance total also
  includes `test_import_hermes_state.py` (3).
- The fresh export stranger smoke produced `conversation_stream=2` and
  `qa_pairs=0` after one direct `sync_turn`; it intentionally did not
  trigger a separate QA flush or observer/E1 cycle. QA pairing and
  ingest preservation are covered by the current focused files listed
  above.
- Items still outside the public-alpha supported surface are recorded in
  [`docs/KNOWN-LIMITATIONS.md`](docs/KNOWN-LIMITATIONS.md) § "What
  the public-alpha does not close" and in
  [`docs/RELEASE-CHECKLIST.md`](docs/RELEASE-CHECKLIST.md)
  § P–S (POST-ALPHA / STABLE).

---

## Historical context (preserved, not the current contract)

The following pre-alpha items are **not** part of the supported
public-alpha surface and are listed only for readers who have
historical context documents:

- A pre-alpha product matrix with tiered offline / BYOK / local
  stack labels. That product framing has been retired; the
  supported public-alpha surface is described in
  [`docs/PUBLIC_ALPHA_SUPPORTED_SURFACE.md`](docs/PUBLIC_ALPHA_SUPPORTED_SURFACE.md).
- A 31-tool plugin surface. Narrowed to 13 in 2026-08-07; the
  supported alpha surface is the 13-tool surface.
- A `hermes memory setup` wizard with auto-config scaffolding. The
  supported alpha flow is the manual `config.yaml` + local-source
  `pip install` flow described in
  [`docs/INSTALL.md`](docs/INSTALL.md).
- A `b_*` / `shou_*` / SQLite-mirror active-memory path. The
  supported alpha surface writes only to `public.explicit_memories`
  via `v3core.active_memory_store.ActiveMemoryWriter`.
- Production infrastructure and credentials are outside this release; the
  supported surface assumes a fresh disposable container with locally
  supplied placeholder credentials.
