# 主题修订如何进入印

[设计目标](YIN-TOPIC-CONTINUITY.zh-CN.md) · [只读审计](YIN-TOPIC-AUDIT.zh-CN.md)

同一张卡先记录“日常逐次部署”，后来用户更正为“日常合并验证，紧急情况除外”。即使新结论排在旧卡末尾，E1 也能读到完整更正和例外。若旧印的一条判断引用了失效依据，下一次成印会排除这条旧判断。其他仍有依据的判断可以保留。模型可以决定这条更正只适用于当前项目，无需把它推广为个人习惯。

## 生效条件

- 适用于使用独立资料库的无作用域 profile。设置了 body.agent_id 或 body.project_id 时，E1 会跳过整份主印合成及随后的身份、态势生成。当前印按 profile 共享，尚无法安全地混合多个范围。这个保护不会删除已有的派生内容。
- 新装走 bootstrap。已有安装从同一提交更新核心和 Hermes 插件，并通过现有 upgrade 流程增加 public.yin_topic_revisions 和两个索引。未安装修订表时保留原有增量路径。各个写入进程应使用相同版本。
- 新表保存主题及结论 ID、状态、内容指纹、已核对存在的 QA 编号、后继 ID 和已交付的印版本。没有复制 QA 原文、标题或结论正文。生成模型会收到获选的主题标题、完整结论、适用时间及来源编号。态势模型可收到最近七天内至多 15 张卡的标题和摘要片段。正式使用前核对现有模型配置和数据外发范围。
- 升级不批量改写旧记忆。第一次正常 E1 会登记当前有可查 supports 的非 legacy_seed 结论。无法还原升级前每次变化。历史种子没有可靠来源时不猜配相似 QA，也不把旧印标题转换为证据。

## 4.20.0 如何核对旧主题卡

假设卡上写着“只有负责人签字后才允许发布”。新材料里的“允许发布”缺少前提，不能给整条旧结论追加证据。Topic V2 在新增或记录问题时只向正文完整相同且唯一的结论追加 QA。没有相同结论就另存一条，有多条相同结论就放弃这次归属。已有的支持关系保持原状。

旧卡拆出的 `legacy_seed` 常常没有结论级来源。正常 E1 运行时会在本地核对以下条件。

1. 主题和结论仍活跃，同一主题的条目通过 `source_qa_id` 指向真实 QA。条目、QA、用户事件的时间均不晚于结论创建时间。
2. QA 的来源是 `qa_sync/<host>/<session_id>/<event_id>` 或 `qa_import/<host>/<session_id>/<event_id>`。原事件的角色为 user，会话来源为 desktop、tui、feishu 或 weixin。缺少标识、来源未知或自动任务均跳过。
3. QA 问句和原事件正文逐字相同。问句去掉首尾空格后必须与整条结论相同，允许多一个旧卡拆分时去掉的末尾句号“。”。重复条目指向同一 QA 只算一次。来源有歧义、命中失效记录或 QA 曾支持已被取代的结论时跳过。摘要、相似文本和助手回答都不能补出原话。

核对成功后，主印模型可收到 `kind=legacy_user_quote` 的记录，包含旧卡完整原文、主题标题、引用编号、QA 编号和用户当时发言的时间 `spoken_at`。沿用现有 E1 模型配置，使用远端模型时这部分文字也会发给该模型。只证明当时说过这句话，不能据此判断现在仍有效或获得操作授权。更正和撤销优先，历史引文使用同一批次的剩余预算。提交和召回会复核引用，来源不再成立时停止沿用相关判断。没有新增表，不改写旧卡、原始对话或 `supports` 关系。

已配置且无项目或 agent 范围的 profile 通过 `v3_get(target="topic_timeline", topic_id=...)` 读当前数据库时，可见额外的 `user_quote.qa_id` 与 `user_quote.spoken_at`。不改变 `evidence_qa_ids`，不把今天的核对结果写进历史时点、区间查询或本地备份。核不到原话时省略该字段。

## 处理与恢复

1. Topic V2 在提交结构化结论和证据的事务里登记变化。仅刷新向量、更新时间或展示标题不会登记新依据。E1 运行前重新核对当前数据库，以补收迁移前材料及绕过常规写入器的最终变化。两个快照之间绕过写入器又恢复原状的变化无法事后还原。
2. 模型只读当前仍有效的完整结论。撤销、更换、停用及失去证据时只送复查标记和关联 ID，避免重新注入被撤回的正文。每批修订上限为 64 条、12,000 字符，按整条计费，放不下就保留待处理并尝试后续条目。单条始终超限会一直待处理，应调查持续的 deferred。日常状态、旧卡预览、观察者印和上一份印有各自的输入路径。
3. 每条判断可带一个或多个引用，如 `【依据:R12,R16】`。编号必须来自本轮送出的有效修订或上一份印仍有效的引用。伪造编号使本轮失败。未附依据的条目标记 `【来源未确认】`。引用和判断一起保存在印正文和对应段落。编号可以回查修订表的 revision_id，再按同一 topic_id 和 claim_id 及 qa_ids 复核来源。来源可解析只证明可追溯，语义仍需独立评估。
4. 生成期间不持有修订锁。提交前重新核对来源和上一版本。发生竞争时丢弃过期候选，下一轮重试。新版本、历史记录和本批实际送达的编号在同一数据库事务里确认。晚提交的较小编号不会被跳过。确认表示已送达生成器，模型可以不采纳。模型调用本身不承诺恰好一次。
5. 修订模式先提交 PG，再原子发布本地印文件，再写检索段落。如果提交后文件发布中断，下一轮从 PG 补回缺失的最新主印文件。段落索引、身份块、态势摘要仍是单独派生步骤。修订不会即时重写旧的身份和态势文件。带引用的段落入库时完整保留行尾依据。工具检索、混合向量召回和自动注入都会逐条剔除依据失效的判断，保留其他有效内容。观察笔记里恰好相同的引用字样不受影响。历史上无标记的旧印无法按编号过滤。

## 升级与验收

由部署方完成可恢复的数据库与配置备份。用管理员已有的安全方式设置 V3CORE_UPGRADE_DSN，避免把连接串放到命令行或回传内容。生产目标先运行只读计划。

```sh
hippocampus upgrade --dry-run --allow-production-read
```

退出码 1 表示有可添加的对象，2 表示拒绝或执行错误。审阅完整计划及 plan_sha256，若出现意料外的对象，先核对版本与数据库。只有得到生产变更授权才使用 `--apply --allow-production-write --confirm-plan-sha` 并传入同一计划的 SHA。应用后复跑预览核对表存在和 would_apply。不要对生产库运行仓库里的 PostgreSQL 测试、手动制造更正或强制触发 E1。回退时恢复先前的双包及配置，保留新增表，旧程序不使用它。

等待正常 E1 运行。只记录选中数 selected、待处理数 deferred、提交数 consumed、实际引用的不同编号数 cited、态势主题数和错误类别。没有新修订或没有长期判断引用时允许为零。没有表、读取失败和查无记录应区分。以下查询仅适用于已完成迁移的资料库。

```sql
BEGIN READ ONLY;
SELECT count(*) FILTER (WHERE consumed_version IS NULL) AS pending,
       count(*) FILTER (WHERE consumed_version IS NOT NULL) AS delivered,
       count(*) FILTER (WHERE revision_kind = 'active') AS active_events
FROM public.yin_topic_revisions;
ROLLBACK;
```

active_events 统计历史事件，不能作为当前唯一结论数。E1 的 dry_run 和模拟时钟回放不会登记或确认生产修订，不能用它们的“新卡片数”推断待处理量。验收回传不得包含私有原文、标题、完整编号、连接串或模型请求。

### 核对当前印和主题结论

等 E1 自然运行后，使用已安装 4.19.0 或更高版本核心的 Python，在含有[验收脚本](../src/v3-core/scripts/yin_revision_audit.py)的源码根目录执行以下命令。可以从独立源码副本运行，无需更换运行中的插件。事先在本机安全地为该进程设置 `V3CORE_AUDIT_DSN`，指向目标 profile 的独立 PostgreSQL 库。不要把连接串写入命令行。

```sh
python -B src/v3-core/scripts/yin_revision_audit.py
```

脚本单独打开一个只读、可重复读的事务，确认只读后查询，结束时回滚并关闭连接。4.19.0 需要查询 topics、topic_claims、topic_claim_evidence、qa_pairs、yin、yin_history 和 yin_topic_revisions。4.20.0 核对历史原话还需要读取 topic_entries、conversation_stream 和 derived_memory_invalidations。脚本使用本机内存检查正文与引用，只输出聚合 JSON。它不会初始化核心、执行成印、调用模型或写入待处理记录。输出中的时间均为 UTC。

| 想核对的事项 | 读数和判断 |
| --- | --- |
| 主题结论有没有依据 | `claims.with_qa / claims.active` 按活跃主题下的活跃结论计数。只有同一主题、同一结论的 supports 能关联到现存 QA 才算，多个 QA 只计一次。历史种子和其他结论分开统计。健康页的 `source_qa_coverage` 统计的是主题条目填写来源编号的比例。 |
| 有多少旧结论能核回原话 | `verified_legacy_user_quotes` 统计当前可核对的旧结论，`current_yin.cited_legacy_user_quotes` 统计当前印实际引用且仍有效的不同原话修订。与 `claims.with_qa` 可能重叠，不能相加。使用 4.19.0 核心或缺少核对表时两项为 null。 |
| 登记和交付是否在前进 | `registered = pending + delivered`。若升级后只见一条登记，且未清理记录，可用 `first_retained_delivered` 跟踪最小修订编号是否已交付。无记录时为 null。生成期间仍可有新登记，快照里的 pending 和生成日志里的 deferred 可能不同。 |
| 这轮是否确实写入 | 核对 `current_yin.history_matches`、`consumed_utc`、`consumed` 与同轮的已提交日志。没有当前印时 `current_yin` 为 null。旧印可能仍位于当前行，单看行存在不能判定新一轮已完成。 |
| 这轮新依据是否被引用 | `cited` 按不同编号计数。`cited_from_current_batch` 只计当前版本交付的有效类型编号，其他版本交付的另列。找不到 active 交付记录的引用计入 `cited_without_active_receipt`。 |
| 引用是否仍有效 | `cited_still_valid` 复核当前版本指纹和 QA 证据。`judgments_fully_linked_now` 只计带引用且全部引用仍成立的项目符号行，`judgments_marked_unconfirmed` 统计显式标记的行。依据可能在成印之后变化。结构可核对不代表模型判断正确。 |

请同时保留当轮日志中的 selected、deferred、consumed、cited、态势活跃主题数和异常类别。没有新一轮提交时，报告未完成和已知原因。不要用旧印引用数、调度器返回或“新卡片数”代替当轮结果。脚本退出码 0 表示已取得快照，1 表示检查失败，2 表示缺少专用连接配置或误传了参数。
