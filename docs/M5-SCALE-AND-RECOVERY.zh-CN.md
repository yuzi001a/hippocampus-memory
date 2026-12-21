# M5 · 规模、故障恢复与候选上线核对

## 1. 合成规模与 ANN 漏召回基准 (`eval.m5_scale_bench`)
- 离线运行：`cd src/v3-core && PYTHONPATH=src python -m eval.m5_scale_bench`
- 覆盖三档规模（`10k` / `100k` / `1m` 原始消息）与四类控制变量（`distractor_density`、`corpus_age_days`、`project_selectivity`、`history_depth`）。
- 结论：低项目选择性（例如 2%）下，全局 ANN 后过滤（先取全局 top-k 再过滤项目）会出现明显 `recall_loss > 0`；采用先作用域过滤（`MATERIALIZED` / pre-filter）后排序可保持 `recall@k = 1.0`。

## 2. 故障与断电重启恢复矩阵 (`eval.m5_fault_recovery`)
- 离线运行：`cd src/v3-core && PYTHONPATH=src python -m eval.m5_fault_recovery`
- 七类故障均在 8000ms 前台预算内、沙盒隔离下验证通过：
  1. PG 断连（保留待写落盘标记，重连后单次恢复，零丢失）
  2. Embedding 离线（授权范围内原文读取与关键词降级，零跨项目泄漏）
  3. Rerank 离线（退回重排前候选，fail-open）
  4. 整理模型离线（保留原文与已提交结论，记录积压）
  5. 提交前崩溃重启（保持未确认并在重启后单次补交）
  6. 提交后回执前崩溃重启（同 `(host, session_id, event_id)` 诚实去重为 `duplicate`）
  7. 修订提交后清缓存前崩溃重启（重启 / `invalidate_recall_caches` 清空旧快照，不复活已撤回结论）

## 3. 历史回填限批让路与双口径进度 (`embedding_backfill`, `pipeline_progress`)
- `embedding_backfill.py` 新增 `--yield-ms` 与 `--pause-file`（底层支持 `yield_seconds` / `foreground_active` / `pause_check`），支持批次间让路前台并在暂停后安全续跑。
- `pipeline_progress.py` 新增 `oldest_pending_live_age_s`、`oldest_pending_qa_age_s` 与 `accounting.markers_and_rows_may_overlap = true`，明确本地待确认标记与 PG 已持久化行数不可直接相加。

- 正式受管模式见[跨宿主持久回填操作手册](M5-MANAGED-BACKFILL.zh-CN.md)，默认关闭。

## 4. 容量与恢复限制清单
| 项目 | 已验证范围 | 限制说明 |
| --- | --- | --- |
| 100 万行实库全表压测 | 合成估算 + 隔离 PG16 小规模查询计划/足迹校验 | 短时 CI 不承载 1M 实库全量写入与建索引，需在独立压测环境执行 |
| 24 小时连续混合负载 | 单次故障与并发模拟 | 24 小时连续长稳测试需在独立实验室环境运行 |
| 真实远程模型抖动 | 本地可插拔故障注入 | 外部 LLM / Embedding / Rerank 真实网络抖动依赖生产/金丝雀观察 |

## 5. M0–M5 候选升级与回滚核对清单
- **升级前**：确认源码提交 SHA、备份目标库、干跑 `upgrade_v0_2.sql`、执行 `task_events.sql` 幂等建表，保持读写开关分项可控。
- **升级后**：核对 `hippocampus doctor --static` 与 `/health` 能力协商，按隔离测试通过的范围逐项启用。
- **回滚顺序**：先停对应写入/外发与受影响读取并冻结后台重试；纯排序问题退回旧路径；误修订按修订 ID 追加补偿与传播失效（不直接降级旧端读取有新范围规则的数据）。
