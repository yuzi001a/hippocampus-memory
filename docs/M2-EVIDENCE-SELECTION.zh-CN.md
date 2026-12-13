# M2 有效证据选择（Effective Evidence Selection）

M2 在 **M1 来源与范围解析契约** 稳定后落地，目标是在**相同注入预算（`max_chars`）** 下降低同源复述挤占与过期污染，同时保留互补片段与必要约束条件。

## 1. 链路可观测性（`RecallTrace` + `LegacySink`）

在保留原有 `pre_fusion_position` / `post_fusion_position` / `rerank_input_position` / `final_position` 基础上，新增隐私安全字段（默认不含正文）：

- **来源与有效状态**：`source_family`、`source_status`、`validity_status`、`scope_status`
- **Rerank 窗口观测**：`rerank_doc_len`、`rerank_full_len`、`rerank_clipped`、`rerank_window_span`、`rerank_window_strategy`
- **入请求最终位置**：`injection_position`、`injection_char_offset`、`injection_char_len`、`injection_unit_kind`，以及整条请求布局 `injection_layout`（由 `MemoryInjector.build_context` 对齐前置块偏移量）
- **影子对比摘要**：`shadow_diffs["m2_shadow"]`

## 2. 核心策略与开关（`prefetch.*`，默认安全关闭）

| 配置键 | 默认值 | 作用 |
| --- | --- | --- |
| `prefetch.m2_shadow_mode` | `false` | 在内存中复用既有候选对比基线与 M2 选中集，**零额外 DB / Rerank 调用、不改返回结果** |
| `prefetch.m2_rerank_window` | `false` | 对超 2000 字长单元在**同一获准片段内**构造对齐 query 的 rerank 窗口，注入时仍输出完整单元 |
| `prefetch.m2_source_dedupe` | `false` | 仅当 `source_status == "ok"` 且同 `(source_family, part_key)` 重复时折叠；**来源未知不折叠、互补 `part_key` 保留** |
| `prefetch.m2_bounded_complement` | `false` | 最多 **1 跳** 有界补取（仅 `revision_relation` 与同会话 `authorized_adjacent`），严格执行 M1 `ReadContext` 范围过滤 |

## 3. 既有特例消融开关（默认保持开启）

为支持无回归对照评测，三项既有特例保留为可配置开关（默认 `true`）：

- `prefetch.m2_last_slot_rerank`：第 30 席强显式记忆换入
- `prefetch.m2_extra_injection_passage`：重排 9–12 席强显式记忆候补
- `prefetch.m2_qa_tail_reclaim`：紧预算下回收 QA 尾部为已匹配显式记忆让位

## 4. 离线对照评测

在 `src/v3-core` 目录下运行确定性离线评测（零网络、零生产数据）：

```bash
python -m eval.m2_evidence_eval
```
