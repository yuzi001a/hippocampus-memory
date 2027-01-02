"""Bilingual CN/EN and code-agent scenario corpus (bilingual_v1) for G5b.

Covers:
  * Chinese (CJK) queries and memories
  * Bilingual CN/EN engineering & code-agent identifier queries
  * Knowledge updates / temporal supersession (TEMPORAL_UPDATE)
  * Archive isolation (ARCHIVE)
  * Negative recall / abstention (NEGATIVE_RECALL with expect_empty_recall)
  * Passive conversation_stream turns and topics recall (lane='passive' / 'hybrid')

All scenarios are purely synthetic and contain zero PII or real secrets.
"""
from __future__ import annotations

from typing import Any


SCENARIOS: list[dict[str, Any]] = [
    # ── USER_PREFERENCE (2) ──────────────────────────────────────────────
    {
        "scenario_id": "G5b-BI-UP-001",
        "category": "USER_PREFERENCE",
        "description": "Chinese user preference for code review language and diff style.",
        "fixtures": [
            {
                "memory_id": "mem_bi_up_001_review_lang",
                "category": "preference",
                "title": "代码评审语言偏好",
                "content": "用户偏好使用中文撰写代码评审意见，并附上精简的 unified diff 示例。",
                "tags": ["代码评审", "中文", "diff"],
            },
            {
                "memory_id": "mem_bi_up_001_distractor",
                "category": "preference",
                "title": "终端配色偏好",
                "content": "终端使用高对比度深色主题。",
                "tags": ["终端", "主题"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "用户偏好用什么语言写代码评审意见？",
                "must_recall": ["mem_bi_up_001_review_lang"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-UP-002",
        "category": "USER_PREFERENCE",
        "description": "Bilingual preference for pytest flags and uv virtualenv workflow.",
        "fixtures": [
            {
                "memory_id": "mem_bi_up_002_pytest",
                "category": "preference",
                "title": "Python 测试执行习惯",
                "content": "本地运行单测优先使用 uv venv 配合 pytest -q --no-header -p no:cacheprovider。",
                "tags": ["pytest", "uv", "测试"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "运行 pytest 单测时推荐什么命令行参数和 uv 环境？",
                "must_recall": ["mem_bi_up_002_pytest"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
    # ── PROJECT_DECISION (2) ─────────────────────────────────────────────
    {
        "scenario_id": "G5b-BI-PD-001",
        "category": "PROJECT_DECISION",
        "description": "Code-agent architecture decision on ActiveMemoryWriter fail-closed scope isolation.",
        "fixtures": [
            {
                "memory_id": "mem_bi_pd_001_scope",
                "category": "decision",
                "title": "ActiveMemoryWriter 作用域隔离约束",
                "content": "项目决定 ActiveMemoryWriter 和 RecallV2Engine 必须保持 fail-closed scope isolation，禁止跨项目隐式回退。",
                "tags": ["ActiveMemoryWriter", "RecallV2Engine", "scope"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "ActiveMemoryWriter 和 RecallV2Engine 的 scope isolation 决策是什么？",
                "must_recall": ["mem_bi_pd_001_scope"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-PD-002",
        "category": "PROJECT_DECISION",
        "description": "Decision to keep PrefetchDeadline fail-open and zero PII in logs.",
        "fixtures": [
            {
                "memory_id": "mem_bi_pd_002_deadline",
                "category": "decision",
                "title": "PrefetchDeadline 超时降级策略",
                "content": "当 PrefetchDeadline 超时时，prefetch_to_context_block 必须 fail-open 返回空上下文，且日志中严禁打印 PII 或原始记忆正文。",
                "tags": ["PrefetchDeadline", "fail-open", "PII"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "PrefetchDeadline 超时后 prefetch_to_context_block 应该怎么处理？",
                "must_recall": ["mem_bi_pd_002_deadline"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
    # ── SESSION_CONTINUITY (2) — exercises passive conversation_stream ───
    {
        "scenario_id": "G5b-BI-SC-001",
        "category": "SESSION_CONTINUITY",
        "description": "Passive conversation_stream turn recalls pending migration task in Chinese.",
        "fixtures": [
            {
                "memory_id": "mem_bi_sc_001_explicit",
                "category": "note",
                "title": "日常备忘",
                "content": "每周五下午同步一次迭代进度。",
                "tags": ["sync"],
            },
        ],
        "sessions": [
            {
                "session_id": "sess_bi_sc_001",
                "conversation_turns": [
                    {
                        "role": "user",
                        "content": "上次我们排查 RecallV2Engine 的 rrf_k=60 参数，决定下个会话先补 LongMemEval 评测基准再调排序权重。",
                        "meta": {"turn_id": "turn_bi_sc_001_rrf"},
                    },
                    {
                        "role": "assistant",
                        "content": "已记录：先补齐 LongMemEval 评测和 dev/heldout 划分，再进行排序参数实验。",
                        "meta": {"turn_id": "turn_bi_sc_001_ack"},
                    },
                ],
            }
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "上次排查 RecallV2Engine 的 rrf_k 参数后决定下一步先做什么？",
                "must_recall": ["turn_bi_sc_001_rrf", "turn_bi_sc_001_ack"],
                "must_recall_rank_max": 3,
                "lane": "passive",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-SC-002",
        "category": "SESSION_CONTINUITY",
        "description": "Hybrid recall across explicit_memories and passive topics table.",
        "fixtures": [
            {
                "memory_id": "mem_bi_sc_002_explicit",
                "category": "fact",
                "title": "CI Python 版本",
                "content": "product-ci 工作流固定使用 Python 3.11 和 PostgreSQL 16。",
                "tags": ["ci", "python"],
            },
        ],
        "topics": [
            {
                "topic_id": "topic_bi_sc_002_m03",
                "title": "M03 派生记忆失效协议",
                "summary": "撤销原始记录时必须级联抑制派生摘要与 topic_v2 卡片，避免幽灵回声。",
                "body": "M03 derived invalidation 依赖 source_id 血缘追踪，确保 test_m03_recall_suppression 持续通过。",
                "keywords": ["M03", "派生记忆", "invalidation", "test_m03_recall_suppression"],
            }
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "M03 派生记忆失效协议和 test_m03_recall_suppression 的要求是什么？",
                "must_recall": ["topic_bi_sc_002_m03"],
                "must_recall_rank_max": 3,
                "lane": "hybrid",
            }
        ],
    },
    # ── STABLE_FACT (2) ──────────────────────────────────────────────────
    {
        "scenario_id": "G5b-BI-SF-001",
        "category": "STABLE_FACT",
        "description": "Code-agent stable fact about schema DDL immutability.",
        "fixtures": [
            {
                "memory_id": "mem_bi_sf_001_schema",
                "category": "fact",
                "title": "schema DDL 冻结规则",
                "content": "评测脚本禁止修改 schema/*.sql 文件，只能复用只读子集或内存表。",
                "tags": ["schema", "ddl", "eval"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "评测脚本可以修改 schema/*.sql 吗？",
                "must_recall": ["mem_bi_sf_001_schema"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-SF-002",
        "category": "STABLE_FACT",
        "description": "Bilingual stable fact on pgvector embedding dimension and bge-m3.",
        "fixtures": [
            {
                "memory_id": "mem_bi_sf_002_embed",
                "category": "fact",
                "title": "默认向量模型与维度",
                "content": "本地 pgvector 检索默认采用 1024 维 bge-m3 向量索引。",
                "tags": ["pgvector", "bge-m3", "embedding"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "pgvector 默认使用什么向量模型和维度？",
                "must_recall": ["mem_bi_sf_002_embed"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
    # ── TEMPORAL_UPDATE / Knowledge Updates (2) ──────────────────────────
    {
        "scenario_id": "G5b-BI-TU-001",
        "category": "TEMPORAL_UPDATE",
        "description": "Knowledge update: staging port migrated from 55432 to 55462 (old archived).",
        "fixtures": [
            {
                "memory_id": "mem_bi_tu_001_old",
                "category": "fact",
                "title": "实验数据库端口（旧）",
                "content": "旧版实验数据库监听在 127.0.0.1:55432，已废弃。",
                "tags": ["lab_db", "port", "deprecated"],
            },
            {
                "memory_id": "mem_bi_tu_001_new",
                "category": "fact",
                "title": "实验数据库端口（当前）",
                "content": "当前实验数据库已迁移至 127.0.0.1:55462，dbname=lab_eval。",
                "tags": ["lab_db", "port", "current"],
            },
        ],
        "actions": [
            {"type": "archive", "memory_id": "mem_bi_tu_001_old"},
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "当前实验数据库端口和 dbname 是多少？",
                "must_recall": ["mem_bi_tu_001_new"],
                "must_not_recall": ["mem_bi_tu_001_old"],
                "must_recall_rank_max": 3,
                "expected_status": "active",
                "lane": "auto",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-TU-002",
        "category": "TEMPORAL_UPDATE",
        "description": "Knowledge update: embedding cache path updated from /tmp/old_cache to /var/cache/hippo_embed.",
        "fixtures": [
            {
                "memory_id": "mem_bi_tu_002_old",
                "category": "decision",
                "title": "向量缓存目录（旧）",
                "content": "早期脚本将向量缓存写入 /tmp/old_cache。",
                "tags": ["cache", "embedding"],
            },
            {
                "memory_id": "mem_bi_tu_002_new",
                "category": "decision",
                "title": "向量缓存目录（最新）",
                "content": "最新规范将离线向量缓存统一存放在 /var/cache/hippo_embed。",
                "tags": ["cache", "embedding", "current"],
            },
        ],
        "actions": [
            {"type": "archive", "memory_id": "mem_bi_tu_002_old"},
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "最新规范的离线向量缓存目录在哪里？",
                "must_recall": ["mem_bi_tu_002_new"],
                "must_not_recall": ["mem_bi_tu_002_old"],
                "must_recall_rank_max": 3,
                "expected_status": "active",
                "lane": "auto",
            }
        ],
    },
    # ── ARCHIVE (2) ──────────────────────────────────────────────────────
    {
        "scenario_id": "G5b-BI-AR-001",
        "category": "ARCHIVE",
        "description": "Archived Chinese API token rotation note must not leak into active recall.",
        "fixtures": [
            {
                "memory_id": "mem_bi_ar_001_archived",
                "category": "fact",
                "title": "已归档旧网关地址",
                "content": "legacy-gateway-alpha.internal 已经彻底下线并归档。",
                "tags": ["gateway", "archived"],
            },
            {
                "memory_id": "mem_bi_ar_001_active",
                "category": "fact",
                "title": "当前网关地址",
                "content": "当前 MCP 网关运行在 mcp-gateway-v3.internal。",
                "tags": ["gateway", "mcp"],
            },
        ],
        "actions": [
            {"type": "archive", "memory_id": "mem_bi_ar_001_archived"},
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "当前 MCP 网关地址是什么？",
                "must_recall": ["mem_bi_ar_001_active"],
                "must_not_recall": ["mem_bi_ar_001_archived"],
                "must_recall_rank_max": 3,
                "expected_status": "active",
                "lane": "auto",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-AR-002",
        "category": "ARCHIVE",
        "description": "Archived Chinese feature flag note must stay isolated.",
        "fixtures": [
            {
                "memory_id": "mem_bi_ar_002_archived",
                "category": "decision",
                "title": "已废弃实验开关",
                "content": "EXPERIMENTAL_LEGACY_BM25 开关已移除并归档。",
                "tags": ["flag", "bm25"],
            },
            {
                "memory_id": "mem_bi_ar_002_active",
                "category": "decision",
                "title": "当前检索开关",
                "content": "当前启用 topic_v2_mode 与 dual_path 混合召回开关。",
                "tags": ["flag", "topic_v2_mode"],
            },
        ],
        "actions": [
            {"type": "archive", "memory_id": "mem_bi_ar_002_archived"},
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "当前启用的检索开关是哪些？",
                "must_recall": ["mem_bi_ar_002_active"],
                "must_not_recall": ["mem_bi_ar_002_archived"],
                "must_recall_rank_max": 3,
                "expected_status": "active",
                "lane": "auto",
            }
        ],
    },
    # ── NEGATIVE_RECALL / Abstention (2) ─────────────────────────────────
    {
        "scenario_id": "G5b-BI-NR-001",
        "category": "NEGATIVE_RECALL",
        "description": "Abstention: unrelated Chinese culinary question against code-agent memories.",
        "fixtures": [
            {
                "memory_id": "mem_bi_nr_001_code",
                "category": "fact",
                "title": "PostgreSQL 索引维护",
                "content": "IVFFlat 向量索引创建后需要执行 ANALYZE。",
                "tags": ["pgvector", "ivfflat"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "川菜麻婆豆腐应该放多少花椒和豆瓣酱？",
                "must_recall": [],
                "must_not_recall": ["mem_bi_nr_001_code"],
                "expect_empty_recall": True,
                "lane": "keyword",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-NR-002",
        "category": "NEGATIVE_RECALL",
        "description": "Abstention: unrecorded Kubernetes cluster region should not trigger false recall.",
        "fixtures": [
            {
                "memory_id": "mem_bi_nr_002_code",
                "category": "fact",
                "title": "Hermes 插件清单校验",
                "content": "v3-hermes-plugin 通过 test_plugin_manifest_contract.py 验证清单契约。",
                "tags": ["hermes", "manifest"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "火星探测车着陆器太阳能板倾角参数是多少？",
                "must_recall": [],
                "must_not_recall": ["mem_bi_nr_002_code"],
                "expect_empty_recall": True,
                "lane": "keyword",
            }
        ],
    },
    # ── DISTRACTOR (2) ───────────────────────────────────────────────────
    {
        "scenario_id": "G5b-BI-DT-001",
        "category": "DISTRACTOR",
        "description": "Distinguish test_p0b4_deterministic_ranking from test_m03_recall_suppression.",
        "fixtures": [
            {
                "memory_id": "mem_bi_dt_001_p0b4",
                "category": "fact",
                "title": "P0B4 确定性排序测试",
                "content": "test_p0b4_deterministic_ranking 验证同分候选按确定性主键排序，不产生抖动。",
                "tags": ["p0b4", "ranking", "deterministic"],
            },
            {
                "memory_id": "mem_bi_dt_001_m03",
                "category": "fact",
                "title": "M03 召回抑制测试",
                "content": "test_m03_recall_suppression 验证已撤销记录不会从派生索引重新召回。",
                "tags": ["m03", "suppression"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "test_p0b4_deterministic_ranking 验证什么行为？",
                "must_recall": ["mem_bi_dt_001_p0b4"],
                "must_recall_rank_max": 1,
                "lane": "auto",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-DT-002",
        "category": "DISTRACTOR",
        "description": "Distinguish dsh-adapter vs pi-adapter Node test commands.",
        "fixtures": [
            {
                "memory_id": "mem_bi_dt_002_dsh",
                "category": "fact",
                "title": "dsh-adapter 测试命令",
                "content": "packages/dsh-adapter 使用 node --test tests/*.test.mjs 运行离线适配测试。",
                "tags": ["dsh-adapter", "node"],
            },
            {
                "memory_id": "mem_bi_dt_002_pi",
                "category": "fact",
                "title": "pi-adapter 冒烟测试",
                "content": "packages/pi-adapter 的 live-pg16.smoke.mjs 需要 HIPPOCAMPUS_CI_PG_DSN。",
                "tags": ["pi-adapter", "pg16"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "packages/pi-adapter 的 live-pg16.smoke.mjs 需要哪个环境变量？",
                "must_recall": ["mem_bi_dt_002_pi"],
                "must_recall_rank_max": 1,
                "lane": "auto",
            }
        ],
    },
    # ── MULTI_RELEVANT (2) ───────────────────────────────────────────────
    {
        "scenario_id": "G5b-BI-MR-001",
        "category": "MULTI_RELEVANT",
        "description": "Multi-evidence bilingual query requiring two complementary offline benchmark rules.",
        "fixtures": [
            {
                "memory_id": "mem_bi_mr_001_sha",
                "category": "decision",
                "title": "外部基准数据集 SHA-256 校验",
                "content": "LongMemEval 与 LoCoMo 外部原始数据集禁止提交到 git，加载器必须执行 SHA-256 校验并在不匹配时 fail-closed。",
                "tags": ["LongMemEval", "LoCoMo", "sha256"],
            },
            {
                "memory_id": "mem_bi_mr_001_split",
                "category": "decision",
                "title": "离线评测 dev 与 heldout 划分",
                "content": "所有离线评测套件统一支持按类别分层的确定性 dev/heldout 划分，防止调参过拟合。",
                "tags": ["LongMemEval", "dev", "heldout"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "LongMemEval 离线评测的数据集 SHA-256 校验和 dev/heldout 划分规范是什么？",
                "must_recall": ["mem_bi_mr_001_sha", "mem_bi_mr_001_split"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-MR-002",
        "category": "MULTI_RELEVANT",
        "description": "Multi-evidence code-agent query across explicit memory and passive topic.",
        "fixtures": [
            {
                "memory_id": "mem_bi_mr_002_explicit",
                "category": "fact",
                "title": "离线评测零外部依赖原则",
                "content": "评测加载器与指标模块只依赖 Python 标准库，不引入新的核心依赖。",
                "tags": ["stdlib", "eval"],
            },
        ],
        "topics": [
            {
                "topic_id": "topic_bi_mr_002_ablation",
                "title": "统一基线对比消融报告",
                "summary": "每次召回 PR 同时输出 dev 与 heldout 两组指标增量。",
                "body": "包含 Recall@5、Recall@10、MRR、NDCG@10、stale_fact_leakage_rate、abstention_precision 和 P95 延迟。",
                "keywords": ["ablation", "Recall@10", "NDCG@10", "heldout"],
            }
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "统一消融报告需要输出哪些指标（Recall@10、NDCG@10）以及离线评测依赖要求？",
                "must_recall": ["mem_bi_mr_002_explicit", "topic_bi_mr_002_ablation"],
                "must_recall_rank_max": 5,
                "lane": "hybrid",
            }
        ],
    },
    # ── CONFLICT_UPDATE (2) ──────────────────────────────────────────────
    {
        "scenario_id": "G5b-BI-CU-001",
        "category": "CONFLICT_UPDATE",
        "description": "Same memory_id with conflicting Chinese payload must fail closed with DURABLE_FAILED.",
        "fixtures": [
            {
                "memory_id": "mem_bi_cu_001_fixed",
                "category": "fact",
                "title": "主分支保护规则",
                "content": "main 分支要求全部 5 项 CI 检查通过后才能合并。",
                "tags": ["ci", "main"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "main 分支合并前的 CI 检查规则是什么？",
                "must_recall": ["mem_bi_cu_001_fixed"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
    {
        "scenario_id": "G5b-BI-CU-002",
        "category": "CONFLICT_UPDATE",
        "description": "Conflict guard on bilingual telemetry retention setting.",
        "fixtures": [
            {
                "memory_id": "mem_bi_cu_002_fixed",
                "category": "decision",
                "title": "遥测日志脱敏规则",
                "content": "所有评测日志严禁输出 DSN 密码或 API Key。",
                "tags": ["security", "dsn"],
            },
        ],
        "queries": [
            {
                "query_id": "Q1",
                "text": "评测日志对 DSN 密码和 API Key 有什么脱敏规则？",
                "must_recall": ["mem_bi_cu_002_fixed"],
                "must_recall_rank_max": 3,
                "lane": "auto",
            }
        ],
    },
]


def all_scenarios() -> list[dict[str, Any]]:
    """Return a shallow copy of the bilingual_v1 scenario list."""
    return list(SCENARIOS)


__all__ = ["SCENARIOS", "all_scenarios"]
