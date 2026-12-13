# M3 通用修订与时间语义（Revision Guard & Temporal Semantics）

M3 在 **M1 来源/范围契约** 与 **M2 有效证据选择** 之上，保证长期记忆的变更、误述更正、暂时例外、并发冲突与历史截点查询具有可验证的确定性语义。

## 1. 提交前核验（`v3core.revision_guard.verify_revision_proposal`）

不额外增加数据库状态列，统一映射为六类逻辑结果：

| 输入场景 | 核验逻辑与结果 (`outcome`) | 阻止的行为 |
| --- | --- | --- |
| 同事件重试或助手复述 | `link_existing_experience` | 增加独立支持票、撤销旧值 |
| 同一事实独立确认 | `append_support_source` | 仅因措辞不同建竞争事实 |
| 明确生效的改变 | `create_effective_version` | 以导入时间替代生效时间 |
| 用户明确指出过去说错 | `record_misstatement_correction` (`misstatement:` 前缀) | 将误述标为曾经证实的事实 |
| 讨论、引述、暂时例外、未来计划 | `keep_context_or_candidate` | 覆盖稳定事实、计划到期自动标为已执行 |
| 多个目标或证据矛盾 | `preserve_conflict` | 用最新/最高余弦/频次武断裁决 |

提交前强制检查：
- **权限与范围**：通过 `memory_scope.can_mutate` 校验操作者，不越权；
- **原话与角色落地**：引用必须在对应角色（如 `user`）原始发言中可核对，但**引文匹配只证明说过这句话，不单独授予权限或执行语义**；
- **并发与过期目标**：目标被其他写者修改或已替代时拒绝（`CONCURRENT_REVISION_CONFLICT`）。

## 2. 提交后追踪与混合摘要退回

通过 `track_post_commit_revision` / `invalidate_recall_caches` / `filter_stale_checkpoint` / `mixed_summary_fallback_units` 协调：
- 复用 `derived_invalidation.propagate_correction` 幂等记录修订传播，重放不产生重复行；
- 修订提交后立即清空池级 `qa_snapshot`、`topic_snapshot`、`qa_keyword` 缓存；
- 统一检查 `topic`、`observer_note`、`yin_paragraph` 与 `session_checkpoint`：失效摘要禁止继续注入（含 `MemoryInjector._get_session_checkpoint` 自动跳过引用失效主题的检查点），混合摘要无法局部修复时通过 `mixed_summary_fallback_units` 按 M1 `ReadContext` 退回到可验证原文。

## 3. 时间语义（`query_topic_claims_timeline` + `claim_recall`）

严格区分三类问答口径：
1. **现在采用什么**：`status = 'active'` 当前结论；
2. **按今天证据看某天有效什么**（`as_of`, `basis='effective'`）：已更正的误述归入 `misstated_claims`，不再进入 `active_at_as_of` 或 `superseded_before_as_of`；
3. **某天当时知道什么**（`as_of` + `known_at`）：严格按 PG 提交回执截断，截点之后的更正对当时不可见；未版本化 `legacy_seed` 文本禁止混入历史截点，受限 `ReadContext` 查询未授权主题直接返回 `SCOPE_UNAUTHORIZED`。
