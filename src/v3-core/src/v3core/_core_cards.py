"""Internal mixin: Card Store and Multi-Expert extraction for V3Core."""
from __future__ import annotations

import logging
from typing import Any

from ._deadline import PrefetchDeadlineExceeded
from .memory_scope import ReadContext
from .types import CardResult

logger = logging.getLogger("v3core")


def _v3core():
    import v3core

    return v3core


class _CardStoreMixin:
    """Card store, card search, and multi-expert extraction methods for V3Core."""

    def store_card(self, category: str, title: str, content: str,
        tags: list[str] | None = None, **kwargs) -> CardResult:
        """写一张主动记忆卡 — P2a (2026-09-09) clean-boundary 路由.

        新契约 (branch p2a/active-memory-clean-boundary-20260909):

        * **唯一真值写入路径**: ``ActiveMemoryWriter`` (来自
          :mod:`v3core.active_memory_store`). 不再调
          ``DeepStore.write_card_strict`` / ``PgEmbedStore.insert_card``
          / ``SqliteCardStore.write_card`` / ``_sync_card_to_topics`` —
          这些 legacy 主动写接口在新的 supported 面上完全停用.
        * **caller 提供的 ``source_id``/``memory_id`` 原值透传**:
          memory_id 与 source_id 同语义, 显式非空 → 原值优先; 都不
          传 → 由 ``ActiveMemoryWriter`` 走内容感知默认 id (sha256 of
          canonical JSON). ``source`` / ``source_j_ids`` 等内部
          provenance 字段原值透传, **不**伪造 QA id.
        * **不初始化 ``self.store`` (legacy DeepStore)**: 旧版入口先
          触发 ``self.store`` lazy 创建. 新版只走 ActiveMemoryWriter,
          不去碰 DeepStore; legacy 路径仍在, 但本方法不再依赖.
        * **派生侧 warning 处理**: ActiveMemoryWriter 已自带
          DERIVED_WARNING / DEDUPLICATED / DURABLE_COMMITTED /
          DURABLE_FAILED 状态机. 本方法只做 ``MemoryWriteResult`` →
          ``CardResult`` 的字段翻译, 不引入第二份状态计算.
        * **CardResult 外部 shape 保持不变**: success / path / error /
          card / source_id / durable / durable_store / status / warnings
          全部填好, 老 caller 无感. ``durable_store`` 对齐
          ``"explicit_memories"`` (writer 的 canonical 真值位置).
        """
        # Forward caller identities separately; the writer owns conflict semantics.
        source_id = kwargs.pop("source_id", "") or ""
        memory_id = kwargs.pop("memory_id", "") or ""
        receiver_id = memory_id or source_id or ""

        # Anti-echo guard: reject explicit memory writes containing any MCP
        # recalled-memory marker or host adapter recall banner before touching PG.
        from .anti_echo import ERR_ECHO_RECAPTURE_REJECTED, contains_anti_echo_in_value

        if (
            contains_anti_echo_in_value(category)
            or contains_anti_echo_in_value(title)
            or contains_anti_echo_in_value(content)
            or contains_anti_echo_in_value(tags)
            or contains_anti_echo_in_value(kwargs.get("why"))
            or contains_anti_echo_in_value(kwargs.get("provenance"))
        ):
            return CardResult(
                success=False,
                durable=False,
                status=ERR_ECHO_RECAPTURE_REJECTED,
                error_code=ERR_ECHO_RECAPTURE_REJECTED,
                durable_store="explicit_memories",
                source_id=receiver_id,
                error=(
                    f"{ERR_ECHO_RECAPTURE_REJECTED}: refusing to store text containing "
                    "a Hippocampus recalled-memory anti-echo envelope or adapter banner"
                ),
                warnings=[],
            )

        # P2a clean boundary: 唯一写入入口.
        from .active_memory_store import ActiveMemoryWriter

        # 复用既有的 PgPool (有就传 pool, 没有就退到 pg). 不开第二份 pool.
        pool = getattr(self, "_pg_pool", None)
        pg = getattr(self, "_pg", None)
        if pg is None:
            try:
                pg = self.pg
            except Exception:
                pg = None

        try:
            writer = ActiveMemoryWriter(pool=pool, pg=pg, config=self.config)
        except Exception as _w_e:
            # 无法构造 writer → 立刻 fail-closed, 不写任何东西,
            # 不去碰 legacy DeepStore.
            return CardResult(
                success=False,
                durable=False,
                status="DURABLE_FAILED",
                durable_store="explicit_memories",
                source_id=receiver_id,
                error=f"active memory writer unavailable: {_v3core()._safe_err(_w_e)}",
                warnings=[],
            )

        # ActiveMemoryWriter.create 内部已做完 canonical id 派生 /
        # ON CONFLICT DO NOTHING / 回读比对 / 嵌入 (post-commit).
        # ``memory_id`` 与 ``source_id`` 等价, 显式非空 → 原值优先.
        write_kwargs: dict[str, Any] = {}
        if memory_id:
            write_kwargs["memory_id"] = memory_id
        if source_id:
            write_kwargs["source_id"] = source_id
        if tags:
            write_kwargs["tags"] = list(tags)
        # provenance: source / source_j_ids / when / where / who / why /
        # confidence / observation_count — 原值透传给 writer, 作为
        # ``provenance`` jsonb 落表. 仅作用域及对应归属参与 ID 派生.
        prov: dict[str, Any] = {}
        supplied_prov = kwargs.get("provenance")
        if isinstance(supplied_prov, dict):
            prov.update(supplied_prov)
        for k in ("source", "source_j_ids", "when", "where",
                  "who", "why", "confidence", "observation_count",
                  "scope", "project_id", "agent_id", "session_id"):
            v = kwargs.get(k)
            if v is None:
                continue
            if isinstance(v, str) and not v.strip():
                continue
            prov[k] = v
        if prov:
            write_kwargs["provenance"] = prov

        try:
            mw_result = writer.create(
                category=category,
                title=title,
                content=content,
                **write_kwargs,
            )
        except Exception as _w_run_e:
            # writer 抛了未捕获异常 — 显式 fail-closed, 不写 SQLite /
            # 不走 legacy. MemoryWriteResult.status 已经处理了
            # DURABLE_FAILED 的常规失败路径, 这里是兜底.
            logger.warning("store_card -> ActiveMemoryWriter 未捕获异常: %s", _v3core()._safe_err(_w_run_e))
            return CardResult(
                success=False,
                durable=False,
                status="DURABLE_FAILED",
                durable_store="explicit_memories",
                source_id=receiver_id,
                error=f"active memory writer raised: {_v3core()._safe_err(_w_run_e)}",
                warnings=[],
            )

        # MemoryWriteResult → CardResult 翻译. CardResult 外部 shape
        # 完全保持; ``durable_store`` 显式标注 ``explicit_memories``
        # (P2a clean boundary 的真值落点), 让工具层/api_delete/审计
        # 都能一眼识别 "走的是新 writer, 不是 legacy DeepStore".
        status = str(mw_result.status or "DURABLE_FAILED")
        success = bool(mw_result.success)
        durable = bool(mw_result.durable)
        warnings: list[str] = list(mw_result.warnings or [])

        # CardResult.path: 旧 caller 期望的 "文件路径" 字段. P2a
        # 新真值路径不再落文件系统; 用 memory_id / source_id 作为
        # 逻辑路径占位 (与 recall_pool / inject 链路一致). 旧 caller
        # 只把它当 receipt 字段, 不再 unlink, 不再当文件读.
        logical_path = (
            f"explicit_memories/{mw_result.memory_id}"
            if mw_result.memory_id else ""
        )

        # 把 MemoryRecord (writer 落表后回读的行) 翻译为 card dict,
        # 字段名与 DeepCard.to_dict() 对齐, 旧 caller 无感.
        card_dict: dict | None = None
        rec = mw_result.record
        if isinstance(rec, dict):
            card_dict = {
                "filename": rec.get("memory_id") or "",
                "category": rec.get("category") or category,
                "date": (rec.get("created_at") or "")[:10] if rec.get("created_at") else "",
                "title": rec.get("title") or title,
                "content": rec.get("content") or content,
                "tags": list(rec.get("tags") or []),
                "source": (rec.get("provenance") or {}).get("source", "active_memory"),
                "path": logical_path,
                "embedding": rec.get("embedding"),
                "when": (rec.get("provenance") or {}).get("when", ""),
                "where": (rec.get("provenance") or {}).get("where", ""),
                "who": (rec.get("provenance") or {}).get("who", ""),
                "why": (rec.get("provenance") or {}).get("why", ""),
                "source_j_ids": (rec.get("provenance") or {}).get("source_j_ids", []),
                "confidence": (rec.get("provenance") or {}).get("confidence", 0.3),
                "observation_count": (rec.get("provenance") or {}).get("observation_count", 1),
            }

        return CardResult(
            success=success,
            path=logical_path,
            error=str(mw_result.error or "") if not success else "",
            card=card_dict,
            source_id=str(mw_result.source_id or receiver_id or ""),
            durable=durable,
            durable_store="explicit_memories",
            status=status,
            warnings=warnings,
        )

    def _sync_card_to_topics(self, category: str, title: str, content: str,
                             tags: list[str] | None = None) -> list[str]:
        """2026-08-08 r7: 主动记忆卡同步进 topics 表 (召回池)。

        手账/主动写卡 (v3_store) 是用户显式想记住的东西 — 观察者被动提炼
        可能漏掉。同步进 topics 后, 主动记忆与被动提炼统一召回。

        P2a (2026-09-09): 这是 PG 真值写入后的派生副作用. 边界规则:
          * **可选的 embedding 派生失败** → 收集为 warnings 返回,
            caller (``store_card``) 合并到 receipt 并升级 status 为
            ``DERIVED_WARNING``. PG 真值不被抹掉.
          * **硬失败 (no-PG / lease 拿不到 / commit 抛错 / notification
            失败)** → 仍抛出 RuntimeError, 由 caller 捕获并升级
            ``DERIVED_WARNING``. 这是 P0 修复: 旧版把所有派生失败都 swallow,
            让 caller 误以为"PG + topics 都成功了", 实际召回池可能半空.

        返回值: ``list[str]`` 派生侧 warnings (可空). 即使空 list 也走
        合并逻辑, caller 不依赖返回值做 hard-error 判断.
        """
        warnings: list[str] = []
        import hashlib as _hl
        # no-PG 必须抛 — caller 必须知道召回池没拿到这条卡
        if not self.pg or not self.pg.is_connected():
            raise RuntimeError(
                "topic derived sync: postgres unavailable or not connected"
            )
        # topic_id: sha256(category+title) 前缀 shou_ 区分主动记忆
        _seed = f"{category}:{title}".encode("utf-8")
        _tid = "shou_" + _hl.sha256(_seed).hexdigest()[:12]
        _emb = None
        _embed_cfg = _v3core().safe_embed_cfg(self.config)
        if _embed_cfg is not None:
            # Derived side: the card is already durable, so a failed embedding is not a
            # hard failure — but it must be ACCOUNTED FOR, not merely warned about. A
            # `warnings` entry lives in memory and dies with the process, so a repair pass
            # could never find the row; the durable marker is what makes it findable. The
            # old code also inherited call_embedding's 3s/0 realtime default here.
            from .embedding import DURABLE_WRITE_EMBED_POLICY
            from .embed_failures import embed_for_write
            _out = embed_for_write(
                f"{title}\n{content}"[:2000], _embed_cfg,
                entity_table="topics", entity_id=_tid,
                phase="topic_derived_sync",
                conn_factory=getattr(self.pg, "open_side_connection", None),
                policy=DURABLE_WRITE_EMBED_POLICY,
            )
            _emb = _out.vector
            if not _out.ok:
                logger.warning(
                    "_sync_card_to_topics embedding %s for %s: class=%s retryable=%s "
                    "marker_recorded=%s — topics 行仍写入 (派生侧降级)",
                    _out.status.value, _tid, _out.error_class, _out.retryable,
                    _out.marker_recorded,
                )
                warnings.append(
                    f"topic derived sync embedding {_out.error_class} after "
                    f"{_out.attempts} attempt(s); retryable={_out.retryable}; "
                    f"durable_marker_recorded={_out.marker_recorded}"
                )
        _emb_str = "[" + ",".join(str(x) for x in _emb) + "]" if _emb else None
        # lease 拿不到 → 抛 (派生侧问题, caller 升级为 DERIVED_WARNING).
        # commit / cursor 抛错 → 同样冒泡. 不再 catch-and-log-and-return.
        with _v3core()._lease_pg_store(self.pg) as conn:
            if not conn:
                raise RuntimeError(
                    "topic derived sync: postgres lease unavailable"
                )
            with conn.cursor() as cur:
                if _emb_str:
                    cur.execute(
                        "INSERT INTO topics (topic_id, title, summary, body, keywords, status, created_at, updated_at, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, 'active', NOW(), NOW(), %s::vector) "
                        "ON CONFLICT (topic_id) DO UPDATE SET title=EXCLUDED.title, body=EXCLUDED.body, "
                        "updated_at=NOW(), embedding=EXCLUDED.embedding",
                        (_tid, title, content[:200], content, tags or [], _emb_str))
                else:
                    cur.execute(
                        "INSERT INTO topics (topic_id, title, summary, body, keywords, status, created_at, updated_at) "
                        "VALUES (%s, %s, %s, %s, %s, 'active', NOW(), NOW()) "
                        "ON CONFLICT (topic_id) DO UPDATE SET title=EXCLUDED.title, body=EXCLUDED.body, updated_at=NOW()",
                        (_tid, title, content[:200], content, tags or []))
            conn.commit()
            logger.info("store_card 同步 topics: %s (%s)", _tid, category)
        # 召回缓存失效: notification 失败也是派生侧问题, 必须抛给 caller
        # 升档为 DERIVED_WARNING, 不让召回池持有陈旧索引.
        self._notify_topic_recall_invalidation()
        return warnings

    def search_cards(self, query: str, category: str | None = None, limit: int = 10,
                     *, read_context: ReadContext | None = None) -> list[dict]:
        """搜索碑卡"""
        from .recall_pool import recall_pool
        cfg = self.config
        embed_cfg = _v3core().safe_embed_cfg(cfg)
        q_emb = None
        # A02 / P2-1: no `query in _EMBED_CACHE` pre-check. A caller must not duplicate the cache's
        # internal state — `cache=True` already reuses a hot query, and a cold query must reach the
        # semantic lane on its first call (the contract the prefetch path already follows).
        # Failure keeps this public path's existing degradation: q_emb=None, keyword lanes continue.
        if embed_cfg is not None:
            try:
                q_emb = _v3core().call_query_embedding(query, embed_cfg, cache=True)
            except ValueError:
                raise
            except PrefetchDeadlineExceeded:
                raise
            except Exception as _qe:
                logger.debug("search_cards: query embedding 失败, 走纯关键词: %s", str(_qe)[:80])
                q_emb = None
        index = self.store.get_index()
        files_meta = index.get("files", {})
        card_index = {}
        for rel, meta in files_meta.items():
            if category and meta.get("category") != category:
                continue
            card_index[rel] = meta
        rerank_cfg = _v3core()._extract_rerank_cfg(cfg)
        # PG fail detection
        pg_connected = self.pg and self.pg.is_connected()
        if pg_connected:
            self._pg_was_connected = True
        pg_fail = self._pg_was_connected and not pg_connected
        
        scope_kw = {"read_context": read_context} if read_context is not None else {}
        hits, _ = recall_pool(query, card_index=card_index, pg=self.pg, q_emb=q_emb,
                           include_card_vector=True,
                           rerank_top_n=_v3core()._resolve_rerank_top_n(rerank_cfg, default=10),
                           rerank_cfg=rerank_cfg, limit=limit,
                           pg_was_connected=self._pg_was_connected,
                           config=cfg,
                           sqlite_store=self.store.sqlite,
                           **scope_kw)

        result = [{
            "source_id": h.source_id,
            "title": h.title,
            "category": h.category,
            "content_preview": h.content_preview[:500],
            "tags": h.tags,
            "cosine": h.cosine,
            "rrf_score": h.rrf_score,
        } for h in hits]
        
        if pg_fail:
            result.append({"warning": "PG disconnected - search degraded to keyword only"})
        
        return result

    def get_status(self, category: str | None = None) -> dict:
        return self.store.status(category)

    def extract_from_session(self, raw_text: str, write: bool = False,
        experts: list[str] | None = None) -> dict:
        # 多专家模式: 同一段对话 → 多个专家 prompt 各产一张卡
        if experts:
            return self._extract_multi_expert(raw_text, experts, write=write)

        # 原通用逻辑 — P2a clean-boundary: extractor 必须以 ``store=None``
        # 调用, 这样不会经由 ``DeepStore`` 走任何 active 写路径.
        # P2a 之前, 这里传 ``store=self.store`` 让 extractor 内部直接
        # 走 ``DeepStore.write_card_strict`` / ``PgEmbedStore.insert_card``
        # 等 legacy 主动写接口 — 现在统一改由 :func:`V3Core.store_card`
        # 路由到 ``ActiveMemoryWriter``. ``store=None`` 是契约; 任何
        # extractor 调用都必须能看到 ``store`` 参数并遵守 ``None``
        # 语义 (不写, 只产 card dict).
        from .extract import extract_from_session as _extract_fn
        cards = _extract_fn(raw_text, self.config, store=None)
        if not write:
            return {"success": True, "count": len(cards), "cards": cards, "write": False}
        # P2a (2026-09-09): 按 strict 真值逐张写, 把每张的 CardResult 透传上去.
        # summary 字段 (durable_written / written / failed / partial_failure /
        # success) 让 caller 能识别"PG 部分失败"而不是混在一起装作"全部成功".
        files: list[dict] = []
        durable_written = 0
        failed = 0
        for card in cards:
            # P2a clean-boundary: **绝不**把 LLM card 自带的 ``source_id``
            # 透传给 ``store_card`` 作为 canonical source_id. canonical id
            # 必须在 ActiveMemoryWriter 内部从 (category, title, 完整 content,
            # tags) 重新派生, 保证 retry → 同 id → idempotent.
            #
            # 仍然透传 ``source`` / ``source_j_ids`` 等 provenance 字段
            # (若 caller 显式给了的话), 它们是 metadata, 不参与 canonical
            # id 计算. ActiveMemoryWriter 会把它们收进 ``provenance`` jsonb.
            card_kwargs: dict = {}
            _csrc = card.get("source")
            if _csrc:
                card_kwargs["source"] = _csrc
            _cjs = card.get("source_j_ids")
            if _cjs:
                card_kwargs["source_j_ids"] = _cjs
            result = self.store_card(
                card.get("category", ""),
                card.get("title", ""),
                card.get("content", ""),
                card.get("tags", []),
                **card_kwargs,
            )
            file_summary = result.to_dict()
            # 兼容老 caller: file_summary 仍带 success/path/card;
            # 新增 durable/source_id/durable_store/status/warnings.
            if result.durable:
                durable_written += 1
            else:
                failed += 1
            files.append(file_summary)
        # P2a (2026-09-09) partial_failure 口径: 只在 0<failed<count 时为
        # True. 全失败 (failed==count) 是 failure 但不是 partial —
        # caller 需要区分"部分失败"与"全军覆没"以便决策 (是否重试).
        partial_failure = 0 < failed < len(cards)
        # ``written`` 口径与 ``durable_written`` 对齐 — 只计真正落到 PG
        # 的卡. P2a 旧版的 ``written=len(files)`` 把所有尝试都算成 "已写"
        # 是 misleading (PG 失败也被记成 written=1). 现在 ``written`` 是
        # durable_written 的同义词, caller 一眼看出"有几张真值落了".
        written = durable_written
        # success 口径:
        #   * 所有尝试都成功 (failed == 0, durable_written > 0) → True
        #   * 至少一张失败 → False (不论其他几张是否 durable=True)
        #   * 没有任何尝试 (cards 空) → True (没失败就当成功)
        overall_success = failed == 0 and (
            durable_written > 0 or written == 0
        )
        return {
            "success": overall_success,
            "count": len(cards),
            "written": written,
            "durable_written": durable_written,
            "failed": failed,
            "partial_failure": partial_failure,
            "files": files,
        }

    def _extract_multi_expert(self, raw_text: str, experts: list[str],
                                write: bool = False) -> dict:
        """多专家模式: 对同一段 raw_text, 广播类别的 prompt 各调一次 LLM, 各产一张碑卡.
        专家名称在 EXTRACTOR_PROMPTS 中有定义才会被处理, 空列表或未知名的别名静静跳过.
        write=False 时仅返回 LLM 输出 (预览); write=True 时写盘.

        P2a (2026-09-09): 聚合字段 (count / cards_count / durable_written /
        written / failed / partial_failure / success) 与
        ``extract_from_session`` 对齐. ``llm_failed`` 不再混入 ``failed`` —
        LLM 调用失败是"输入没拿到", 与 PG 真值写入失败是两件事, caller 需
        要分别审计. ``written`` 现在只计 durable 成功 (旧版
        ``written=len(results)`` 把所有结果都算"已写", 是 misleading).
        """
        llm = _v3core().LLMClient(self.config)

        results: list[dict] = []   # 预览结果 / 写卡结果
        cards_count = 0            # 写入成功的碑卡数 (result.success)
        durable_written = 0        # 真值落入 PG 的卡数 (result.durable)
        written = 0                # durable_written 的同义别名, 与
                                   # extract_from_session 对齐
        failed = 0                 # PG 写失败的卡数 (result.durable=False)
        llm_failed = 0             # LLM 调用失败的专家数 (与 failed 分开)
        experts_used: list[str] = []

        for expert_name in experts:
            prompt = _v3core().EXTRACTOR_PROMPTS.get(expert_name)
            if not prompt:
                # 别名不在专家表 → 静静跳过
                continue
            experts_used.append(expert_name)

            user_msg = "从以下对话提取内容:\n\n" + raw_text
            try:
                # llm.chat(system, messages, temperature) — 全 positional 参
                content = llm.chat(
                    prompt,
                    [{"role": "user", "content": user_msg}],
                    temperature=0.3,
                )
            except Exception as e:
                from . import _safe_err
                logger.warning("专家[%s] LLM 调用失败: %s", expert_name, _v3core()._safe_err(e))
                llm_failed += 1
                results.append({
                    "expert": expert_name,
                    "category": expert_name,
                    "success": False,
                    "error": _v3core()._safe_err(e)[:200],
                })
                continue

            content = (content or "").strip()
            if not content:
                results.append({
                    "expert": expert_name,
                    "category": expert_name,
                    "success": True,
                    "content": "",
                })
                continue

            if not write:
                # 只预览 — 不写盘
                results.append({
                    "expert": expert_name,
                    "category": expert_name,
                    "success": True,
                    "content": content,
                })
                continue

            # 写盘 — 利用 store_card
            # store_card 内部已生成 b_{category}_{date}_{ms}-{safe}.md,
            # category = expert_name, 文件名自然带专家前缀
            result = self.store_card(
                expert_name,                                   # category → 文件名前缀
                f"专家提取: {expert_name}",   # title
                content,                                       # content
                tags=[expert_name, "expert-extract", "multi-expert"],
            )
            # P2a: 用 strict 真值计数 + 透传 receipt, 让 caller 能
            # 区分"durable 成功"和"PG 部分失败".
            if result.success:
                cards_count += 1
            if result.durable:
                durable_written += 1
                written += 1
            else:
                failed += 1
            results.append({
                "expert": expert_name,
                "category": expert_name,
                "success": result.success,
                "durable": result.durable,
                "durable_store": result.durable_store,
                "source_id": result.source_id,
                "status": result.status,
                "warnings": list(result.warnings),
                "path": result.path,
                "error": result.error,
                "content": content,
            })

        # P2a (2026-09-09) 聚合口径 — 与 ``extract_from_session`` 对齐:
        #   * partial_failure: PG 真值写入失败数 > 0 即 True (与 LLM 失败分开算)
        #   * success: failed == 0 且 llm_failed == 0 且至少一张 durable=True
        #     (若 experts_used 为空 → 没失败也算 True, 但 cards_count=0)
        # P2a (2026-09-09) partial_failure 口径: 只在 0<failed<count 时为
        # True. 全失败 (failed==count) 是 failure 但不是 partial —
        # caller 需要区分"部分失败"与"全军覆没". count 是 experts_used
        # 数 (不是 experts requested 数 — 别名未匹配的不算尝试).
        partial_failure = 0 < failed < len(experts_used)
        overall_success = (
            failed == 0
            and llm_failed == 0
            and (durable_written > 0 or len(experts_used) == 0)
        )
        return {
            "success": overall_success,
            "mode": "multi-expert",
            "experts_requested": list(experts),
            "experts_used": experts_used,
            "count": len(experts_used),
            "cards_count": cards_count,
            "written": written,
            "durable_written": durable_written,
            "failed": failed,
            "llm_failed": llm_failed,
            "partial_failure": partial_failure,
            "results": results,
            "message": (
                f"提取完成: {len(experts_used)} 位专家 → {cards_count} 张卡"
            ),
        }
