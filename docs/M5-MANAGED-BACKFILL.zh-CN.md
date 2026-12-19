# M5 · 跨宿主持久回填

本功能补齐 [M5 规模与恢复](MEMORY-ROADMAP.zh-CN.md#m5--让记忆增长时仍然可用) 的可运维回填环节，不代表整个 M5 已上线。先在隔离副本验证；不加新参数时旧工作流不变。

在 `src/v3-core` 运行。两台宿主按现有配置机制选择**同一个 PostgreSQL 数据库**。已安装 v3-core 时可省略 `PYTHONPATH=src`。

```sh
# 一次性安装作业元数据表（需建表权限；不会开始回填）
PYTHONPATH=src python -m v3core.tools.embedding_backfill --control install --apply
# 主机 A：首次运行，或用同名作业继续
PYTHONPATH=src python -m v3core.tools.embedding_backfill --table conversation_stream \
  --managed-job history-001 --apply --limit 100 --max-seconds 45
# 主机 B：只查看、请求暂停、解除暂停
PYTHONPATH=src python -m v3core.tools.embedding_backfill --control status
PYTHONPATH=src python -m v3core.tools.embedding_backfill --control status --managed-job history-001
PYTHONPATH=src python -m v3core.tools.embedding_backfill --control pause --managed-job history-001 --apply
PYTHONPATH=src python -m v3core.tools.embedding_backfill --control resume --managed-job history-001 --apply
```

- 用直连或会话级池；不能依赖事务级连接池持有 session advisory lock。一个库同时只允许一个**受管**进程；不要与旧未受管回填并跑。日志只用非敏感作业名。状态不含筛选详情、源记录 ID、正文或模型凭据；默认列最近 50 个受管作业。
- 暂停完成正在处理的一行后生效；解除暂停不自动启动工作进程，再执行主机 A 的同名命令即可。每页最多 16 条，未传时间预算时默认 60 秒。时间预算不强杀正在执行的 SQL 或模型请求。以 `phase` 判断是否耗尽；成功退出并不意味着完成。退出码 4 表示有暂时故障、停在重试点。
- 首次启动记录主键上界；持久水位在 canonical 提交后推进。提交后、回执前掉线时已写好的向量不会被重写，但 `rows_repaired` 是持久回执下界，不等同实际向量覆盖。换筛选/模型，或纳入后续插入或重写的行时用新作业名；上界不是整个 MVCC 快照。受管 `--max-chars` 仍过滤候选，不额外执行一个全表计数。
- 通过实测确认后，在 **Hermes provider / HTTP bridge 进程**配置 `HIPPOCAMPUS_MANAGED_BACKFILL_FOREGROUND=1` 后重启宿主。只给实际 prefetch 物理连接临时标记，归还归零，不把任意后台 SQL 算成前台。跨数据库排除；跨角色可见性以部署权限为准，先实测。有时限的小批让路不是未打标入口的实时保障。同样的作业回执也进入启用后的现有 `/status`。
- 回滚：暂停并等待工作进程退出，再移除宿主前台信号开关；无需删除作业表或撤销已经提交的向量。控制与状态不需要模型凭据。

## 验收

```sh
# 只在本地隔离 PG16/17+pgvector；DSN 显式指定数字回环地址和非默认端口
PYTHONPATH=src python -m pytest -q tests/test_m5_managed_backfill_pg.py
```

测试通过 `HIPPOCAMPUS_TOPIC_V2_TEST_DSN` 接入允许建库的临时实例，自建并删除随机测试数据库，不读取插件配置或既有数据库正文。真实验证 PG 提交、掉线、线程并发、物理租约与实际 CLI 分支。Embedding 用合成替身，未测试真实用户库、外部模型、跨物理机器部署、百万元素规模和 24 小时长稳。
