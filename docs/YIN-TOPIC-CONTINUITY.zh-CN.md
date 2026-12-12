# 印与主题卡如何共同维持长期记忆

2026-12-12 · 设计提案 · [只读审计方法](YIN-TOPIC-AUDIT.zh-CN.md) · [设计哲学](DESIGN-PHILOSOPHY.md) · [路线图 PR #117](https://github.com/yuzi001a/hippocampus-memory/pull/117) · [议题 #97](https://github.com/yuzi001a/hippocampus-memory/issues/97)

**先验证一个假设。主题卡持续回答“一件事现在怎样、为什么变了”，印从不同经历中形成“遇到类似情形时应该注意什么”的长期认识。两者配合原始证据，能否让新会话接得准、少重犯旧错，同时少带入无关记忆？** 在回答之前，优先检查已有路径，不增加画像字段、管理界面或新的长期记忆库。

## 1. 同一段经历应留下什么

假设一次升级中，团队连续生成了几批候选版本，最后只部署了一批。后来团队又明确说，日常修补可以合并验证，紧急修复仍需单独上线。

| 层次 | 应留下的内容 | 不能从中推出什么 |
| --- | --- | --- |
| 迹 · 原始事件与 QA | 负责人的决定、构建记录、目标环境的回执，各自带来源与时间 | 一条“已合并”不能证明已上线。助手重复解释五遍也只转述了原有依据。 |
| 主题卡 · 具体事情的演变 | 本项目当前确认运行的版本、前一版、选择依据、未完成验证与适用例外 | 这个项目的规则不能直接推广到所有项目。 |
| Observer · 近期观察 | 最近几轮发生的变化、尚未解决的矛盾、需要继续跟踪的事项 | 阶段性解释不能单独构成长期判断的又一份独立证据。 |
| 印 · 跨经历形成的认识 | 多次独立经历支持时，形成“通常宜减少重复部署，遇紧急情况先核对例外”的判断，保留依据与适用边界 | 不能把一次抱怨写成“永远不验证”，更不能把惯例当成本轮授权。 |

收到“继续上次的升级”时，先由主题卡和最近回执定位进展。印提示要检查是否真有必要再次部署。若只有构建回执，下一步是核实运行态。若已有生效回执，下一步是验证结果。**换掉一条回执就应改变具体行动，长期认识可以保持不变。** 反过来，如果后来多个独立项目推翻了过去的惯例，印应能改变，而各项目当年的经历依然可查。

稳定档案沿用宿主的 USER.md / MEMORY.md 等能力。用户明确保存的记忆沿用原写入、修订和权限契约。日常更新靠自然对话和可验证回执完成，现有人工更正入口保留给少数例外。

## 2. 三条约束

1. **主题卡影响印。** 主题第一次出现、旧结论被更正、适用条件改变、原依据被撤销，均可能要求重新审视印。日常状态变化留在卡中。只有改变长期理解的材料才应影响印。
2. **印引导查证。** 印可以提供一个需要核对的条件或相关主题线索。保留从当前问题独立检索原文和反例的路径，不许让印过滤掉与自己矛盾的证据。一次没有新增依据的召回、重述或滚动摘要不能提高原判断的可信度。
3. **证据约束两者。** 区分用户决定、助手推断、工具观察和转述。原话能证明说过什么，运行回执能证明当时观察到什么。版本、项目和时间匹配后再判断适用性。无法判定时允许不注入或保留未决状态。历史查询仍可解释旧结论为何改变。

权限、幂等、持久化、预算与恢复由底层保证。整理印之前就要限定可读材料。混合来源的读者范围不得超过各输入读者范围的交集。范围不明的内容保持隔离，不得通过摘要、缓存、前缀或远端重排扩大可见性。检索偏好永远不能改变访问权限。

## 3. 实现核对与待验证问题

以下链接固定在 [4.17.4](https://github.com/yuzi001a/hippocampus-memory/tree/31825ba37151dfc7d98a61017da962868b47b5aa)，便于与运行反馈对齐。其他版本、配置覆盖和实际执行分支要分别核对。下表只说明代码允许的行为，未对任何生产库下结论。

| 位置 | 可以确认的实现 | 需要核实的影响 |
| --- | --- | --- |
| [E1 增量输入](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L551-L609) 与 [Topic V2 写入](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/topic_v2.py#L3556-L3566) | E1 的 PG 主路径按 `created_at > lastE1Run` 取活跃卡。常规冲突更新只推进 `updated_at`。旧卡的修订未必被这条查询取到。 | 有多少旧卡真的改了结论？最新观察或其他输入是否传递了变化？以更新时间计数只能估计候选规模。 |
| [读取上一份印](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L506-L521)、[合成输入](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L650-L695)、[态势总览](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L1010-L1048) | E1 还接收上一份印与最新 Observer 笔记。态势总览另取近七天按更新时间排序的最多 15 张卡。PG 无卡时还有 [SQLite 回退](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L610-L648)。 | 要分开检查长期印、近期态势与实际进入模型的上下文。一个通道缺材料不能推出全部通道都没看到。 |
| [Topic 正文](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/topic_v2.py#L293-L308) 与 [单卡预览](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L585-L600) | E1 去掉 Topic V2 头后取正文前 300 个字符。有效结论、条件和来源可能位于后部。 | 测量落在边界上与完全在边界后的结论。长文占比本身无法衡量漏掉的意义。 |
| [默认输出](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L348-L372) 与 [来源注释](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L722-L749) | 默认章节为“我是谁、怎么判断、行为基线”。自动加入 topic 来源注释的章节叫“关注领域”。模型另可写可读的标题引用。 | 分别统计人工可读的引用和机器可解的关联。缺少注释不能直接判定内容无依据。 |
| [来源标识](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L589-L597) 与 [链式查找](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/recall_pool.py#L219-L258) | 一处生成 `topic/标题`，精确查找却要求 `topics.topic_id`。且 [该链路的锚点](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/recall_pool.py#L5103-L5132) 取自主题预览。 | 区分标题唯一、同名歧义、ID 可解和运行时实际使用。不能宣称所有印段落都在这条链路上被解析。 |
| [印段落写入](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L1212-L1230) 与 [PG 落库](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/pg_store.py#L1163-L1204) | E1 计算相似主题并传入 metadata，所示 `yin_segment` 写入 SQL 没有保存这组 ID。 | 核实实际表与其他写入路径。向量邻近可作查找线索，不能充当句子依据。 |
| [写入进度](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/e1.py#L1101-L1123) 与 [多主题保护](https://github.com/yuzi001a/hippocampus-memory/blob/31825ba37151dfc7d98a61017da962868b47b5aa/src/v3-core/src/v3core/topic_v2.py#L2109-L2120) | 常规运行在尾部写 `lastE1Run`。Topic V2 不因粗粒度 QA 区间就废弃整段印。 | 核对取卡与记进度之间的并发更新，以及同段中一条结论被撤销、另一条仍然成立的情况。 |

## 4. 如果审计支持这个方向

**第一步，证明旧卡变化能被看见。** 在隔离库复现“创建 → 成印 → 更新同一张卡 → 再成印”，再加入读后提交、同一时刻多卡、断电重试、删除或停用卡和仅刷新向量的对照。只把 `created_at` 换成 `updated_at` 无法区分语义修订和维护，也不能消除并发漏读。先验证可否依据已提交修订和来源变化做幂等消费，必要时在同一事务登记待处理项。消费成功后确认，失败可重试，不能仅靠时间戳或最大序号越过未完成项。

**第二步，让印中一条判断能找到依据。** 先复用 [结论与证据关系](../src/v3-core/schema/topic_claims.sql) 和既有修订链，试验以稳定的主题 ID、结论 ID、来源版本和原文区间表达支持与反例。标题只供人读。比较前 300 字与同等总预算下的完整变更结论、限制和撤销信息。已有旧印不能精确回链时保留“来源未确认”，不猜造历史关系。

**第三步，修订局部判断。** 旧依据被更正时，先停止把受影响的判断当成现状，保留不受影响的其他判断。查找新的有效依据或退回原文，再决定保留、缩小适用范围、撤销或标未知。同步核对身份块、态势、检查点和可检索旧段落。沿用 [派生失效机制](M03-CORRECTION-PROPAGATION.md)，不假定它已能逐句重建印。

**第四步，检验印有没有帮助。** 固定同一组历史、宿主、模型与预算，比较仅原始证据、主题卡加原文、再加入印、最后让印提供有界的检索线索。四组均保留同等访问限制与原文核验能力。每组都测下一步是否正确、旧说法是否误用、反例是否送达、无关请求能否沉默、成本和延迟。加入一组故意过时的印，确认直接证据能推翻它。

若主题卡与原文足以完成某类任务，就让该类任务少用印。若印只改善跨经历判断，就按需使用。若问题集中在主题归并和结论版本，先修主题卡。若两者都正确而宿主未收到完整依据，转查选块与上下文组装。只读审计决定先做哪个实验，最终效果由隔离回放和宿主验收判定。
