"""Internal mixin: Recall, prefetch, anchor expansion, and context assembly for V3Core."""
from __future__ import annotations

import contextlib
import json
import logging
import re
import threading
from typing import Any

from ._deadline import (
    DEFAULT_WARMUP_BUDGET_SECONDS,
    PREFETCH_CONNECT_TIMEOUT_SECONDS,
    PrefetchDeadline,
    PrefetchDeadlineExceeded,
    bind_store_deadline,
    coerce_deadline,
)
from .generated_context_contract import (
    GeneratedContextError,
    validate_identity_block,
    validate_situation_overview,
)
from .injector import MemoryInjector
from .memory_scope import ReadContext

logger = logging.getLogger("v3core")


def _v3core():
    import v3core

    return v3core


class _RecallAssemblyMixin:
    """Identity/situation reading, prefetch, anchor expansion, and context assembly for V3Core."""

    # ── 身份核心 ──
    # 身份块由 E1 每天写印时一并生成；实时注入路径只读现成文件。
    # 文件缺失时才退化为最新印原文截断，保证旧数据/首次升级仍可用。
    _IDENTITY_BLOCK_MAX_LEN = 500

    def _compress_yin_to_identity(self) -> str:
        """DEPRECATED: 旧身份注入路径，已被 MemoryInjector 替代。
        保留作向后兼容，新代码请调用 build_memory_context('')。

        身份块由 E1 每天写时生成（identity_block.md），本方法纯读；
        文件缺失时截断最新印兜底 —— 但**兜底也必须通过输出契约校验**。

        P0 (2026-09-21): ``identity_block.md`` 与 ``situation_overview.md`` 是同一
        缺陷类的两个注入面（同一写路径、同一 provider、同样被逐字注入每个新
        session）。读侧与写侧共用
        ``generated_context_contract.validate_identity_block`` 做**同一份**校验 ——
        校验在内容被返回（即将注入）之前进行。

        fail-closed 语义：
          * 校验失败 → 返回 ""，绝不返回原文；
          * mtime 缓存只可能持有**通过校验**的值；
          * 磁盘上是"更新但非法"的文件 → 返回 ""，绝不回退到更旧的缓存块；
          * 读异常不再无条件回退缓存 —— 缓存值必须在**本次调用**同样通过校验
            才允许返回；
          * 缺文件的 legacy 印截断兜底走同一个校验器：兜底不得绕过注入边界。
        """
        base_path = self._get_base_path()
        identity_path = base_path / "identity_block.md"

        # 正常路径只读 E1 生成的身份块；mtime 变化时刷新进程内缓存。
        pg_handle = getattr(self, "_pg_pool", None) or getattr(self, "_pg", None)
        if identity_path.exists():
            try:
                identity_mtime = identity_path.stat().st_mtime
                raw_disk = identity_path.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                if pg_handle is not None and raw_disk:
                    from .derived_dependency import check_artifact_freshness, content_sha256

                    freshness = check_artifact_freshness(
                        pg_handle,
                        base_path,
                        "identity_block",
                        content_sha256_hex=content_sha256(raw_disk),
                        file_mtime=identity_mtime,
                    )
                    if freshness.stale:
                        self._identity_block = None
                        self._identity_block_mtime = 0.0
                        requested = self._request_derived_rebuild_async(
                            reason=",".join(freshness.reasons) or "stale_identity_block"
                        )
                        self._record_derived_context_status(
                            "identity_block", freshness, rebuild_requested=requested
                        )
                        logger.warning(
                            "身份核心依赖已失效，暂停注入并请求重算 (来源=%s, reasons=%s)",
                            identity_path.name,
                            ",".join(freshness.reasons),
                        )
                        return ""
                    self._record_derived_context_status("identity_block", freshness)
                if (
                    self._identity_block is not None
                    and identity_mtime <= self._identity_block_mtime
                ):
                    # 缓存只可能持有通过校验的成品（见下方写入缓存的唯一位置）。
                    return self._identity_block

                block = raw_disk
                if not block:
                    return ""

                # ── 输出契约闸门（读/注入侧，P0 2026-09-21）──
                # 校验失败 → ""，绝不注入原文；也绝不回退到更旧的缓存块。
                try:
                    validated = validate_identity_block(block)
                except GeneratedContextError as _contract_e:
                    logger.warning(
                        "身份核心未通过输出契约，已拒绝注入 (来源=%s, reason=%s, "
                        "chars=%d, detail=%s)",
                        identity_path.name, _contract_e.reason, len(block),
                        _contract_e.detail,
                    )
                    return ""

                self._identity_block = validated
                self._identity_block_mtime = identity_mtime
                logger.info("身份核心已读取 (来源=%s)", identity_path.name)
                return validated
            except Exception as e:
                logger.warning("身份块读取失败: %s", _v3core()._safe_err(e))
                return self._validated_identity_cache()

        # 文件缺失：缓存若已存在，也必须在**本次调用**通过校验才允许返回。
        if self._identity_block is not None:
            return self._validated_identity_cache()

        logger.warning("E1 未生成身份块，用截断兜底")
        y_dir = base_path / "y"
        if not y_dir.exists():
            return ""

        try:
            yin_files = sorted(
                y_dir.glob("y_*.md"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not yin_files:
                return ""

            latest = yin_files[0]
            text = latest.read_text(encoding="utf-8", errors="replace")
            if pg_handle is not None and text.strip():
                try:
                    from datetime import datetime, timezone
                    from . import derived_invalidation as _di
                    from .yin_revisions import filter_recalled

                    yin_mtime = datetime.fromtimestamp(
                        latest.stat().st_mtime, tz=timezone.utc
                    )
                    with _di._lease(pg_handle) as _yconn:
                        filtered = filter_recalled(
                            _yconn, [{"content": text, "created_at": yin_mtime}]
                        )
                    if not filtered:
                        return ""
                    text = str(filtered[0].get("content") or "")
                except Exception as _yfilt_e:
                    logger.debug("身份核心 legacy 印过滤跳过: %s", _v3core()._safe_err(_yfilt_e)[:100])
            # 优先从"我是谁"段落开始截取。
            match = re.search(r'(?:^|\n)\s*#+\s*我是谁[\s\S]*', text)
            block = match.group(0) if match else text
            if len(block) > self._IDENTITY_BLOCK_MAX_LEN:
                cut = block[:self._IDENTITY_BLOCK_MAX_LEN]
                boundary = max(cut.rfind('\n'), cut.rfind('。'))
                if boundary >= self._IDENTITY_BLOCK_MAX_LEN * 0.6:
                    cut = cut[:boundary + 1]
                block = cut.rstrip() + "\n（截断自印原文，500 字以内）"

            # ── 兜底也必须过同一道闸门（P0 2026-09-21）──
            # 缺文件不等于可以绕过注入边界：截断自印原文同样是"将被逐字注入"
            # 的内容，校验不通过就返回 ""（宁可不注入，也不注入未校验内容）。
            try:
                block = validate_identity_block(block)
            except GeneratedContextError as _fallback_e:
                logger.warning(
                    "身份核心兜底（截断自印原文）未通过输出契约，拒绝注入 "
                    "(来源=%s, reason=%s, chars=%d, detail=%s)",
                    latest.name, _fallback_e.reason, len(block), _fallback_e.detail,
                )
                return ""

            self._identity_block = block
            self._identity_block_mtime = 0.0
            logger.info("身份核心使用截断兜底 (%d 字, 来源=%s)", len(block), latest.name)
            return block
        except Exception as e:
            logger.warning("身份核心截断兜底失败: %s", _v3core()._safe_err(e))
            return self._validated_identity_cache()

    def _validated_identity_cache(self) -> str:
        """退化路径：缓存值必须在**本次调用**通过校验才允许返回。

        不允许把"读到坏东西"降级成"继续用可能也是坏的东西" —— 缓存校验失败即
        清空缓存并返回 ""（fail-closed）。
        """
        cached = self._identity_block
        if cached:
            try:
                validate_identity_block(cached)
                return cached
            except Exception:
                self._identity_block = None
                self._identity_block_mtime = 0.0
        return ""

    # ── 系统态势总览（手帐机制 C） ──
    # 态势总览由 E1 写印后顺带生成（situation_overview.md），本方法纯读。
    # 与身份块同模式：mtime 变化时刷新缓存；文件缺失则返回空串（不注入，静默）。
    # 注入格式: "## 系统态势\n{content}" — 与身份块的"## 我是谁"段平级。
    def _read_situation_overview(self) -> str:
        """读取 E1 生成的系统态势总览（手帐机制 C：prefetch 固定注入）

        P0 (2026-09-21): 该产物被逐字注入每个新 session，所以读侧与写侧共用
        ``generated_context_contract.validate_situation_overview`` 做**同一份**
        校验 —— 校验在加 ``## 系统态势`` 前缀**之前**进行。

        fail-closed 语义：
          * 校验失败 → 返回 ""，绝不返回原文；
          * mtime 缓存只可能持有**通过校验**的值；
          * 读异常不再无条件回退缓存 —— 缓存值必须在**本次调用**同样通过校验
            才允许返回；
          * 磁盘上是"更新但非法"的文件 → 返回 ""，绝不回退到更旧的缓存块。

        Returns:
            "## 系统态势\n{content}" — 文件存在、mtime 变化且通过校验时。
            "" — 文件不存在、内容为空、未通过校验或读取失败时（静默，不阻塞注入链路）。
        """
        base_path = self._get_base_path()
        situation_path = base_path / "situation_overview.md"

        if not situation_path.exists():
            # 文件缺失 → 静默返回空串（首次升级/未跑过 E1 的正常情况）
            return ""

        try:
            situation_mtime = situation_path.stat().st_mtime
            raw_disk = situation_path.read_text(
                encoding="utf-8", errors="replace"
            ).strip()
            pg_handle = getattr(self, "_pg_pool", None) or getattr(self, "_pg", None)
            if pg_handle is not None and raw_disk:
                from .derived_dependency import check_artifact_freshness, content_sha256

                freshness = check_artifact_freshness(
                    pg_handle,
                    base_path,
                    "situation_overview",
                    content_sha256_hex=content_sha256(raw_disk),
                    file_mtime=situation_mtime,
                )
                if freshness.stale:
                    self._situation_overview = None
                    self._situation_overview_mtime = 0.0
                    requested = self._request_derived_rebuild_async(
                        reason=",".join(freshness.reasons) or "stale_situation_overview"
                    )
                    self._record_derived_context_status(
                        "situation_overview", freshness, rebuild_requested=requested
                    )
                    logger.warning(
                        "系统态势总览依赖已失效，暂停注入并请求重算 (来源=%s, reasons=%s)",
                        situation_path.name,
                        ",".join(freshness.reasons),
                    )
                    return ""
                self._record_derived_context_status("situation_overview", freshness)
            # mtime 未变 → 直接返回进程内缓存（毫秒级）
            # 缓存只可能持有通过校验的成品（见下方写入缓存的唯一位置）。
            if (
                self._situation_overview is not None
                and situation_mtime <= self._situation_overview_mtime
            ):
                return self._situation_overview

            block = raw_disk
            if not block:
                return ""

            # ── 输出契约闸门（读/注入侧，P0 2026-09-21）──
            # 必须在加注入前缀之前校验：前缀本身是一个 level-2 标题，加上去之后
            # 就再也过不了结构校验了。校验失败 → ""，绝不注入原文。
            try:
                validated = validate_situation_overview(block)
            except GeneratedContextError as _contract_e:
                logger.warning(
                    "系统态势总览未通过输出契约，已拒绝注入 (来源=%s, reason=%s, "
                    "chars=%d, detail=%s)",
                    situation_path.name, _contract_e.reason, len(block),
                    _contract_e.detail,
                )
                # fail-closed: 绝不回退到更旧的缓存块，也绝不污染缓存。
                return ""

            # 注入格式: 与身份块的"## 我是谁"平级
            formatted = _v3core()._SITUATION_INJECT_PREFIX + validated
            self._situation_overview = formatted
            self._situation_overview_mtime = situation_mtime
            logger.info("系统态势总览已读取 (来源=%s, %d 字)", situation_path.name, len(formatted))
            return formatted
        except Exception as e:
            logger.warning("系统态势总览读取失败: %s", _v3core()._safe_err(e))
            # 退化路径：缓存值必须在**本次调用**同样通过校验才允许返回，
            # 否则清掉缓存并返回 ""（不再无条件回退）。
            cached = self._situation_overview
            if cached:
                try:
                    validate_situation_overview(_v3core()._situation_payload_of(cached))
                    return cached
                except Exception:
                    self._situation_overview = None
                    self._situation_overview_mtime = 0.0
            return ""

    # ── 召回 ──

    @contextlib.contextmanager
    def _user_recall_priority(self):
        """Mark an active user-facing recall so background warmup yields the pool."""
        lock = getattr(self, "_user_recall_lock", None)
        idle_ev = getattr(self, "_user_recall_idle", None)
        if lock is None or idle_ev is None:
            yield
            return
        with lock:
            self._active_user_recalls = int(getattr(self, "_active_user_recalls", 0)) + 1
            idle_ev.clear()
        try:
            yield
        finally:
            with lock:
                rem = max(0, int(getattr(self, "_active_user_recalls", 0)) - 1)
                self._active_user_recalls = rem
                if rem == 0:
                    idle_ev.set()

    def warmup_recall_paths(
        self,
        *,
        budget_s: float = DEFAULT_WARMUP_BUDGET_SECONDS,
        stop_event: threading.Event | None = None,
        query: str = "__v3_warmup__",
    ) -> dict[str, Any]:
        """Warm PG pool, TopicRecallCache, QA/topic snapshots, and embedding/recall paths.

        Safe to run in a background thread after ``initialize()``: uses a
        dedicated budget, yields to active user recalls, never touches
        ``MemoryInjector`` or ``_session_contexts``, and records no
        user-facing ``recall_telemetry`` samples.
        """
        import time as _t

        def _aborted() -> bool:
            return bool(
                getattr(self, "_core_closed", False)
                or getattr(self, "_core_fenced", False)
                or (stop_event is not None and stop_event.is_set())
            )

        t0 = _t.perf_counter()
        eff_budget = max(0.5, float(budget_s))
        deadline = PrefetchDeadline(budget_s=eff_budget)
        report: dict[str, Any] = {
            "ok": False,
            "elapsed_ms": 0.0,
            "budget_s": eff_budget,
            "pool_warmed": 0,
            "topic_recall_warmed": False,
            "qa_snapshot_warmed": False,
            "topic_snapshot_warmed": False,
            "embed_warmed": False,
            "prefetch_warmed": False,
            "yielded_to_user": False,
            "yield_count": 0,
            "stage_skips": {},
            "stage_errors": {},
            "aborted": False,
            "error": "",
        }

        def _yield_if_user_active() -> None:
            if (
                int(getattr(self, "_active_user_recalls", 0) or 0) > 0
                and not _aborted()
                and not deadline.is_exceeded()
            ):
                report["yielded_to_user"] = True
                report["yield_count"] = int(report["yield_count"]) + 1
                idle_ev = getattr(self, "_user_recall_idle", None)
                if idle_ev is not None:
                    idle_ev.wait(timeout=min(3.0, max(0.05, deadline.remaining())))

        def _record_stage_skip(stage: str, exc: BaseException) -> None:
            msg = f"{type(exc).__name__}: {_v3core()._safe_err(exc)[:120]}"
            report["stage_skips"][stage] = msg
            logger.info("warmup_recall_paths stage=%s skipped (budget): %s", stage, msg)

        def _record_stage_error(stage: str, exc: BaseException) -> None:
            msg = f"{type(exc).__name__}: {_v3core()._safe_err(exc)[:120]}"
            report["stage_errors"][stage] = msg
            logger.warning("warmup_recall_paths stage=%s failed: %s", stage, msg)

        try:
            # Stage 1: headroom-aware PG pool warmup (never starve user first turn)
            _yield_if_user_active()
            pool = getattr(self, "_pg_pool", None)
            if not _aborted() and pool is not None and callable(getattr(pool, "lease", None)):
                leases: list[Any] = []
                try:
                    pool_max = int(
                        getattr(pool, "_max_connections", 0)
                        or getattr(pool, "_max", 0)
                        or getattr(pool, "max_connections", 0)
                        or 2
                    )
                    target = min(2, max(1, pool_max - 2)) if pool_max >= 3 else 1
                    existing = 0
                    stats_fn = getattr(pool, "stats", None)
                    if callable(stats_fn):
                        try:
                            existing = int((stats_fn() or {}).get("total", 0))
                        except Exception:
                            existing = 0
                    if existing >= target:
                        report["pool_warmed"] = existing
                    else:
                        for _ in range(target):
                            if (
                                _aborted()
                                or deadline.is_exceeded()
                                or int(getattr(self, "_active_user_recalls", 0) or 0) > 0
                            ):
                                if int(getattr(self, "_active_user_recalls", 0) or 0) > 0:
                                    report["yielded_to_user"] = True
                                    report["yield_count"] = int(report["yield_count"]) + 1
                                break
                            rem = deadline.remaining()
                            lease_timeout = min(2.0, max(0.2, rem))
                            if rem > PREFETCH_CONNECT_TIMEOUT_SECONDS + 0.5:
                                lease = pool.lease(timeout=lease_timeout, deadline=deadline)
                            else:
                                lease = pool.lease(timeout=lease_timeout)
                            leases.append(lease)
                        report["pool_warmed"] = max(existing, len(leases))
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("pool", exc)
                except Exception as exc:
                    _record_stage_error("pool", exc)
                finally:
                    for lease in leases:
                        try:
                            lease.close()
                        except Exception:
                            pass

            # Stage 2: TopicRecallCache / TopicRecall matrix load
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded():
                try:
                    cache = getattr(self, "topic_recall_cache", None)
                    getter = getattr(cache, "get_topic_recall", None)
                    if callable(getter):
                        getter()
                        report["topic_recall_warmed"] = True
                    else:
                        tr = getattr(self, "_topic_recall", None)
                        ensure = getattr(tr, "_ensure_loaded", None)
                        if callable(ensure):
                            ensure()
                            report["topic_recall_warmed"] = True
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("topic_recall", exc)
                except Exception as exc:
                    _record_stage_error("topic_recall", exc)

            # Stage 3a: QA snapshot cache pre-load
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded() and self.pg is not None:
                try:
                    from .recall_pool import warm_qa_snapshot

                    report["qa_snapshot_warmed"] = bool(
                        warm_qa_snapshot(self.pg, self.config, deadline=deadline)
                    )
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("qa_snapshot", exc)
                except Exception as exc:
                    _record_stage_error("qa_snapshot", exc)

            # Stage 3b: Topic snapshot cache pre-load
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded() and self.pg is not None:
                try:
                    from .recall_pool import warm_topic_snapshot

                    report["topic_snapshot_warmed"] = bool(
                        warm_topic_snapshot(self.pg, self.config, deadline=deadline)
                    )
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("topic_snapshot", exc)
                except Exception as exc:
                    _record_stage_error("topic_snapshot", exc)

            # Stage 4: Embedding cold-start HTTP/TLS & model warmup
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded():
                try:
                    embed_cfg = _v3core().safe_embed_cfg(self.config)
                    if embed_cfg is not None:
                        _v3core().call_query_embedding(
                            query,
                            embed_cfg,
                            cache=True,
                            timeout=max(0.1, min(6.0, deadline.remaining())),
                            retries=0,
                        )
                        report["embed_warmed"] = True
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("embed", exc)
                except Exception as exc:
                    _record_stage_error("embed", exc)

            # Stage 5: Fast-lane throwaway prefetch (warms recall_pool SQL plans without telemetry/dedupe)
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded():
                try:
                    self.prefetch(
                        query,
                        limit=1,
                        deadline=deadline,
                        fast_lane=True,
                        record_telemetry=False,
                    )
                    report["prefetch_warmed"] = True
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("prefetch", exc)
                except Exception as exc:
                    _record_stage_error("prefetch", exc)

            report["aborted"] = _aborted()
            report["ok"] = not report["aborted"]
        except Exception as exc:
            report["error"] = _v3core()._safe_err(exc)[:120]
            logger.warning("warmup_recall_paths error: %s", report["error"])
        finally:
            report["elapsed_ms"] = round((_t.perf_counter() - t0) * 1000.0, 2)
            self._last_warmup_report = report
            logger.info(
                "V3Core warmup_recall_paths elapsed=%.1fms pool=%s topic=%s qa_snap=%s topic_snap=%s embed=%s prefetch=%s yielded=%s skips=%s errors=%s aborted=%s",
                report["elapsed_ms"],
                report["pool_warmed"],
                report["topic_recall_warmed"],
                report["qa_snapshot_warmed"],
                report["topic_snapshot_warmed"],
                report["embed_warmed"],
                report["prefetch_warmed"],
                report["yielded_to_user"],
                len(report["stage_skips"]),
                len(report["stage_errors"]),
                report["aborted"],
            )
        return report

    def prefetch(
        self,
        query: str,
        limit: int = 5,
        fmt: str = "list",
        *,
        deadline=None,
        fast_lane: bool = False,
        record_telemetry: bool = True,
        read_context: ReadContext | None = None,
        trace: Any = None,
    ):
        """Recall — topic 卡优先，不足时走印→topic→原始对话链式召回"""
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="core prefetch")
        priority_cm = self._user_recall_priority() if record_telemetry else contextlib.nullcontext()
        with priority_cm:
            return self._prefetch_impl(
                query,
                limit=limit,
                fmt=fmt,
                deadline=deadline,
                fast_lane=fast_lane,
                record_telemetry=record_telemetry,
                read_context=read_context,
                **({"trace": trace} if trace is not None else {}),
            )

    def _prefetch_impl(
        self,
        query: str,
        limit: int = 5,
        fmt: str = "list",
        *,
        deadline=None,
        fast_lane: bool = False,
        record_telemetry: bool = True,
        read_context: ReadContext | None = None,
        trace: Any = None,
    ):
        if read_context is None:
            read_context = _v3core().recall_read_context(getattr(self, "config", None))
        scope_args = {} if read_context is None else {"read_context": read_context}
        # P1.3 + A2 outer admission — minimal local seam: acquire just
        # before the recall_pool call below and release in a finally
        # scoped to that single call.  Rejection returns a controlled
        # empty/marker outcome that does NOT fall through to the legacy
        # unguarded fallback further down.  We do not restructure the
        # surrounding try/except to keep existing semantics intact.
        outer_token = None
        pool = getattr(self, "_pg_pool", None)
        if pool is not None and hasattr(pool, "try_acquire_outer_reader"):
            outer_token = pool.try_acquire_outer_reader()
            if outer_token is None:
                logger.debug(
                    "prefetch: outer admission rejected, returning empty recall"
                )
                return [] if fmt != "chain" else {
                    "type": "recall_pool",
                    "cards": [],
                    "count": 0,
                }
        try:
            with (
                contextlib.closing(outer_token)
                if outer_token is not None
                else contextlib.nullcontext()
            ):
                import time as _t
                from .recall_pool import AsyncQueryEmbed, recall_pool
                from .recall_telemetry import RecallTimingRecord, get_recall_telemetry
                _t_total0 = _t.perf_counter()
                _stage_timings: dict[str, float] = {}
                embed_cfg = _v3core().safe_embed_cfg(self.config)
                q_emb = None
                _q_emb_future = None
                # 2026-08-09: 首轮也算向量 — 原设计"query 在缓存才算"导致首轮查询
                # (用户问一次的问题) 永远只有关键词, QA 向量语义匹配(speech vs event)失效。
                # embedding 一次 ~100ms, 相对召回收益可接受。缓存仍生效(同 query 复用)。
                if embed_cfg is not None:
                    if deadline is None:
                        _q_emb_future = AsyncQueryEmbed(
                            lambda: _v3core().call_query_embedding(query, embed_cfg, cache=True)
                        )
                    else:
                        deadline.check(context="query embedding")
                        _emb_timeout = max(0.001, min(3.0, deadline.remaining()))
                        _q_emb_future = AsyncQueryEmbed(
                            lambda: _v3core().call_query_embedding(
                                query,
                                embed_cfg,
                                cache=True,
                                timeout=_emb_timeout,
                                retries=0,
                            )
                        )

                # 2026-09-02 P1.3.1: forward rerank cfg/top_n so this public path
                # also exercises the rerank caller (same contract as
                # prefetch_to_context_block).
                _rerank_cfg = _v3core()._extract_rerank_cfg(self.config)
                _rerank_endpoint = _rerank_cfg.get("endpoint") if isinstance(_rerank_cfg, dict) else ""
                # P1.3 + A2 admission: own outer-reader token already admitted
                # above → tell recall_pool so the prefill worker reservation
                # does not double-count it; outer_token is released by
                # contextlib.closing as soon as setup/recall_pool finishes or
                # raises (the rest of the try-block below — _hit_dict / cards /
                # fmt branching — is left untouched so dedupe/PDE/legacy
                # semantics remain byte-for-byte identical).
                _timed_out = False
                try:
                    ret, _ = recall_pool(
                        query,
                        config=self.config,
                        pg=self.pg,  # 2026-08-09: 传 pg — 否则 keyword 段走 SQLite, QA 原文维不执行
                        q_emb=q_emb,
                        q_emb_future=_q_emb_future,
                        include_keyword=True,
                        # 2026-08-09: 补 include_card_vector=True — 原调用没传, recall_pool 默认 False
                        # → 向量分支 (TopicRecall + QA 原文向量检索) 整个没跑, 召回只有关键词
                        # → QA 原文 cos=0 只靠 ILIKE, RRF 被 topic 状态摘要压 (LGBTQ 查询 QA 排 17+ 名)
                        include_card_vector=True,
                        # 2026-08-06: 旧表(v3_cards/v3_messages/v3_effective)不再参与召回 —
                        # 用 recall_pool 默认 False (topics 是唯一检索索引)
                        limit=limit,
                        pg_was_connected=self._pg_was_connected,
                        core=self,
                        deadline=deadline,
                        rerank_top_n=_v3core()._resolve_rerank_top_n(_rerank_cfg, default=30),
                        rerank_cfg=_rerank_cfg,
                        # P1.3 + A2 follow-up: own outer-reader token already
                        # admitted above → tell recall_pool so the prefill
                        # worker reservation does not double-count it.
                        outer_admitted=outer_token is not None,
                        fast_lane=fast_lane,
                        stage_timings=_stage_timings,
                        telemetry_source="",
                        **({"trace": trace} if trace is not None else {}),
                        **scope_args,
                    )
                except PrefetchDeadlineExceeded:
                    _timed_out = True
                    raise
                finally:
                    if record_telemetry:
                        try:
                            get_recall_telemetry().record(
                                RecallTimingRecord(
                                    total_ms=round((_t.perf_counter() - _t_total0) * 1000.0, 2),
                                    embed_ms=float(_stage_timings.get("embed_ms", 0.0)),
                                    keyword_ms=float(_stage_timings.get("keyword_ms", 0.0)),
                                    vector_ms=float(_stage_timings.get("vector_ms", 0.0)),
                                    topic_ms=float(_stage_timings.get("topic_ms", 0.0)),
                                    yin_notes_ms=float(_stage_timings.get("yin_notes_ms", 0.0)),
                                    fusion_ms=float(_stage_timings.get("fusion_ms", 0.0)),
                                    rerank_ms=float(_stage_timings.get("rerank_ms", 0.0)),
                                    fast_lane=bool(fast_lane),
                                    hit_count=len(ret) if not _timed_out and "ret" in locals() else 0,
                                    timed_out=_timed_out,
                                    rerank_skipped=bool(fast_lane or not _rerank_endpoint),
                                    source="crl" if fast_lane else "prefetch",
                                )
                            )
                        except Exception:
                            pass

            def _hit_dict(h):
                d = {
                    "source_id": h.source_id,
                    "title": h.title,
                    "score": h.rrf_score,
                    "kind": h.kind,
                    "content_preview": (h.content_preview or "")[:200],
                }
                t_intent = getattr(h, "temporal_intent", None)
                if t_intent:
                    d["temporal_intent"] = str(t_intent)
                act_claims = getattr(h, "active_claims", None)
                if act_claims:
                    d["active_claims"] = [
                        {
                            "claim_id": str(c.get("claim_id") or ""),
                            "claim_text": str(c.get("claim_text") or ""),
                            "effective_at": c.get("effective_at"),
                            "evidence_qa_ids": list(c.get("evidence_qa_ids") or ()),
                        }
                        for c in act_claims
                        if isinstance(c, dict)
                    ]
                sup_claims = getattr(h, "superseded_claims", None)
                if sup_claims:
                    d["superseded_claims"] = [
                        {
                            "claim_id": str(s.get("claim_id") or ""),
                            "claim_text": str(s.get("claim_text") or ""),
                            "supersede_reason": str(s.get("supersede_reason") or ""),
                            "superseded_at": s.get("superseded_at"),
                        }
                        for s in sup_claims
                        if isinstance(s, dict)
                    ]
                scoped_memory = read_context is not None and h.kind in ("active_memory", "qa")
                if act_claims or sup_claims or scoped_memory:
                    full_content = str(getattr(h, "content", "") or "")
                    if full_content:
                        # recall_pool already selected the passage. The context
                        # formatter must budget this whole unit, including its tail.
                        d["content"] = full_content if scoped_memory else full_content[:1200]
                return d

            cards = [_hit_dict(h) for h in ret]
            if fmt == "chain":
                # 2026-08-06: _chain_yin_segments 退役 — v3_effective yin_segment 是
                # 观察者 v2 前死数据 (155 条不更新)。链式溯源走:
                #   v3_get_message_context (按 source_id 取原文) /
                #   prefetch.chain_recall (已接 topics+topic_entries 新架构)
                return {"type": "recall_pool", "cards": cards, "count": len(ret)}
            return cards
        except PrefetchDeadlineExceeded:
            raise
        except ValueError:
            raise
        except Exception as e:
            logger.warning("prefetch topic 召回失败，回退旧路: %s", _v3core()._safe_err(e)[:100])
            # 旧路兜底
            from .prefetch import prefetch as _prefetch
            embed_cfg = _v3core().safe_embed_cfg(self.config)
            q_emb = None
            if embed_cfg is not None:
                # 2026-09-04 P1.3.1 deadline-closure: the legacy fallback's
                # ``call_embedding`` was an unguarded blocking call that
                # could outlive the prefetch budget.  When a deadline is
                # supplied we honour it: pre-check the budget, clamp the
                # per-call timeout to ``max(0.001, min(3.0,
                # deadline.remaining()))``, force ``retries=0``, and re-check
                # after the call so a tight budget surfaces immediately.
                # ``deadline=None`` keeps the legacy ``cache=True`` call
                # byte-for-byte (existing behaviour).  ``PrefetchDeadlineExceeded``
                # propagates through the outer ``except PrefetchDeadlineExceeded:
                # raise`` chain — no broad catch swallows the signal.
                if deadline is not None:
                    deadline.check(context="core prefetch legacy fallback")
                    _legacy_timeout = max(0.001, min(3.0, deadline.remaining()))
                    q_emb = _v3core().call_query_embedding(query, embed_cfg, cache=True,
                                           timeout=_legacy_timeout, retries=0)
                    deadline.check(context="core prefetch legacy fallback post-call")
                else:
                    q_emb = _v3core().call_query_embedding(query, embed_cfg, cache=True)
            index = self.store.get_index()
            return _prefetch(
                query, limit, self.config, index.get("files", {}), self.pg, q_emb,
                pg_was_connected=self._pg_was_connected, fmt=fmt, core=self,
                deadline=deadline, **scope_args,
            )

    def prefetch_to_context_block(self, query: str, session_id: str = "",
                                    max_chars: int | None = None, *, deadline=None,
                                    read_context: ReadContext | None = None,
                                    trace: Any = None) -> str:
        """格式化召回为上下文块 — topic 卡优先

        session_id 传进来时自动判断是否新 session，新 session 追加尾巴原文补漏。

        2026-08-18 follow-up 统一注入预算 (设计：docs/provider-injection-budget-design-20260818.md):
          - caller 传入的 max_chars (非 None) 必须 override config 的 10000
            budget；作用于正常 embed/recall_pool 主路径，不只在 fallback 路径
            生效；
          - 选择策略保留：完整单元 (完整 topic 卡头+正文 / 完整 QA) 贪心放入,
            放不下整体跳过, 不切字符串 (无 `body[:N]` / `yin[:N]` 切片);
          - yin 不再走 `[:min(...)]` 平切; 完整 yin 放不下就跳过;
          - 返回值 (含 prefix / content / yin / graph hint) 计入同一 budget,
            最终 ≤ max_chars;
          - 兼容旧调用: max_chars=None / 缺参 → 走 config budget (旧行为).
        """
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="core context")
        config = getattr(self, "config", None)
        if read_context is None:
            read_context = _v3core().recall_read_context(
                config, session_id=session_id or getattr(self, "_active_session_id", "")
            )
        if read_context is not None:
            hits = self.prefetch(query, limit=8, deadline=deadline, read_context=read_context, trace=trace)
            return _v3core().format_scoped_recall(hits, max_chars, config=config, trace=trace)
        dedupe_context = None
        dedupe_snapshot = None
        legacy_given = None
        legacy_given_snapshot = None

        def _rollback_dedupe_state() -> None:
            """Undo only this invocation's session dedupe mutations on PDE."""
            if dedupe_context is not None and dedupe_snapshot is not None:
                dedupe = dedupe_context.injection_dedupe
                dedupe.clear()
                dedupe.update(dedupe_snapshot)
            if legacy_given is not None and legacy_given_snapshot is not None:
                legacy_given.clear()
                legacy_given.update(legacy_given_snapshot)

        # v4 fix: _tail_given_to 用 OrderedDict (LRU) 替换 set, maxlen=1000,
        # 防止长跑进程 (子代理/回放/test session) 累积几千个 session_id 占几十 MB。
        is_new = False
        effective_session_id = session_id or getattr(self, "_active_session_id", "")
        contexts = getattr(self, "_session_contexts", None)
        if effective_session_id and isinstance(contexts, dict):
            context = self.get_session_context(effective_session_id)
            if context is not None:
                dedupe_context = context
                dedupe_snapshot = dict(context.injection_dedupe)
                dedupe = context.injection_dedupe
                is_new = not bool(dedupe.get("tail_given"))
                # Provisional commit: PDE handlers restore the exact
                # snapshot; a successful call keeps this legacy-equivalent
                # dedupe state.
                dedupe["tail_given"] = True
        elif session_id:
            # Legacy V3Core.__new__ / fake-core compatibility only.
            from collections import OrderedDict
            given = getattr(self, "_tail_given_to", None)
            if given is None:
                given = OrderedDict()
                self._tail_given_to = given
            legacy_given = given
            legacy_given_snapshot = given.copy()
            if session_id not in given:
                is_new = True
                given[session_id] = True
                given.move_to_end(session_id)
                if len(given) > 1000:
                    given.popitem(last=False)
        try:
            embed_cfg = _v3core().safe_embed_cfg(self.config)
            if deadline is None and getattr(self, "_runtime", None) is None and self._topic_recall is None:
                from .topic_recall import TopicRecall
                self._topic_recall = TopicRecall(embed_cfg, pool=getattr(self, "_pg_pool", None))
                self._topic_recall._ensure_loaded()
                # 2026-08-09 (W-5): 去掉冗余 count 查询 — _topic_recall_count 只被守护线程 (319行) 使用,
                # 此处初始化后从不更新, 且新主路径不走 TopicRecall, count 无消费方
            # 优化: 去掉 query in _EMBED_CACHE 前置条件 — 首轮也走 TopicRecall 快路径。
            # 原因: call_embedding 自带 10 分钟缓存，同 query 二次调用命中极快；
            #       若首轮因 query 不在缓存跳过 TopicRecall，会落到旧路 prefetch → chain_recall → _chain_fallback_file
            #       全文件扫描，几千文件 Python 循环 = 5-6s，贴 8s 预算线，波动即超时。
            # TopicRecall.match 内部本身有 try/except，embedding 失败会降级 (走 format_context 返回空)。
            # 2026-08-09: 主路径改走 recall_pool (与评测/prefetch 同链路) —
            # 原实现只走 TopicRecall 5 卡, QA 原文维/稀有词加权在生产注入完全不可用
            # (评测 63.6% 是 prefetch 链路的分数, 生产注入走老路 = 假实现风险)
            # ── P1.3 + A2 admission: outer reader seam (local try/finally
            # wrapping ONLY the recall_pool call below; the surrounding
            # outer try/except structure is left untouched). ──
            if embed_cfg is not None:
                # P1.3 + A2 outer admission — controlled reject returns
                # empty context and skips the recall_pool call entirely.
                outer_token = None
                pool = getattr(self, "_pg_pool", None)
                if pool is not None and hasattr(pool, "try_acquire_outer_reader"):
                    outer_token = pool.try_acquire_outer_reader()
                    if outer_token is None:
                        logger.debug(
                            "prefetch_to_context_block: outer admission rejected, returning empty context"
                        )
                        return ""
                try:
                    with (
                        contextlib.closing(outer_token)
                        if outer_token is not None
                        else contextlib.nullcontext()
                    ):
                        from .recall_pool import AsyncQueryEmbed, recall_pool
                        q_emb = None
                        _ctx_q_emb_future = None
                        if embed_cfg is not None:
                            if deadline is None:
                                _ctx_q_emb_future = AsyncQueryEmbed(
                                    lambda: _v3core().call_query_embedding(query, embed_cfg, cache=True, timeout=3, retries=0)
                                )
                            else:
                                deadline.check(context="context query embedding")
                                _ctx_emb_timeout = max(0.001, min(3.0, deadline.remaining()))
                                _ctx_q_emb_future = AsyncQueryEmbed(
                                    lambda: _v3core().call_query_embedding(
                                        query,
                                        embed_cfg,
                                        cache=True,
                                        timeout=_ctx_emb_timeout,
                                        retries=0,
                                    )
                                )
                        # 2026-09-02 P1.3.1: forward rerank cfg/top_n so the real PG
                        # keyword path actually exercises the rerank caller. When the
                        # endpoint is unset we pass rerank_top_n=None so recall_pool
                        # skips rerank — never silently disabling an explicit endpoint.
                        _rerank_cfg = _v3core()._extract_rerank_cfg(self.config)
                        # Keep the retrieval depth fixed. A larger limit also expands
                        # keyword and vector searches before the rerank cut.
                        injection_limit = 8
                        injection_passages = []
                        # P1.3 + A2: outer token is guarded immediately across
                        # setup and recall_pool, and released as soon as
                        # recall_pool finishes. The wider block is left
                        # untouched so existing dedupe/PDE/legacy semantics
                        # remain byte-for-byte identical.
                        hits, _ = recall_pool(
                            query, config=self.config, pg=self.pg, q_emb=q_emb,
                            q_emb_future=_ctx_q_emb_future,
                            include_keyword=True, include_card_vector=True,
                            limit=injection_limit,
                            injection_passages=injection_passages,
                            core=self,
                            deadline=deadline,
                            rerank_top_n=_v3core()._resolve_rerank_top_n(_rerank_cfg, default=30),
                            rerank_cfg=_rerank_cfg,
                            **({"trace": trace} if trace is not None else {}),
                            # P1.3 + A2 follow-up: own outer-reader token
                            # already admitted above → tell recall_pool so
                            # the prefill worker reservation does not
                            # double-count it.
                            outer_admitted=outer_token is not None,
                        )
                    if _ctx_q_emb_future is not None:
                        q_emb, _ = _ctx_q_emb_future.resolve(deadline=deadline)
                    if hits:
                        parts: list[str] = []
                        # 2026-08-09 (t6 围栏): 注入引导段 — 只做中性描述 + 诚实性约束
                        # 2026-08-11 修正: 原"可能包含答案线索，请从中寻找"是评测引导词(评测集答案必然在历史里=泄露测试结构),
                        # 生产=幻觉放大器(记忆里没有答案时逼模型硬找=编造)。改为通用原则: 信息不足如实说明。
                        # 2026-08-09 (C-2 修复): 引导段只在有实际内容时输出 — 全空时避免"只有引导没内容"脏输出
                        # 2026-08-16 config 化: inject.max_chars (默认 10000 = v5 实测; 甲骨文硬件可调小)
                        config_max = int((self.config.get("inject") or {}).get("max_chars", 10000))
                        # 2026-08-18 follow-up FU1: caller max_chars override
                        # 必须作用于此 embed/recall_pool 主路径 (不止 fallback)。
                        # 设计: 完整单元走"放过就放过, 放不下整体跳过"。
                        MAX_INJECT_CHARS = max_chars if max_chars is not None else config_max
                        # 直接调用时每路初选用软配额，余量交给弹性填充。
                        # 调用方传入 max_chars 时，初选使用已预扣前置块的实际预算。
                        QA_FLOOR = ANCHOR_FLOOR = TOPIC_FLOOR = 0 if max_chars is not None else 2000
                        anchor_parts: list[str] = []
                        qa_parts: list[str] = []
                        topic_parts: list[str] = []
                        passage_ids_by_index: dict[int, str] = {}
                        part_meta: dict[str, tuple[str, str]] = {}
                        try:
                            anchor_parts = self._anchor_expand(query, embed_cfg, q_emb, deadline=deadline)
                        except ValueError:
                            raise
                        except PrefetchDeadlineExceeded:
                            raise
                        except Exception:
                            pass
                        for h in [*hits[:injection_limit], *injection_passages]:
                            content = (h.content or h.content_preview or "").strip()
                            if not content:
                                continue
                            if h.kind == 'topic':
                                # v2: QA 引用回填时间戳 — 主题卡 body 的 [5904] → [5904 @2023-04-20]
                                _t_unit = f"━━━ {h.title} ━━━\n{self._attach_qa_timestamps(content, deadline=deadline)}"
                                topic_parts.append(_t_unit)
                                part_meta.setdefault(_t_unit, (h.source_id, h.kind))
                            elif h.kind == 'yin':
                                # yin 走独立完整段落通道；不混入 QA 配额，避免重复并抢占 QA 预算。
                                # 最终是否放入由下方完整 unit 预算统一决定，绝不切片。
                                continue
                            elif h.kind == 'active_memory':
                                if getattr(h, "matched_span", None) is not None:
                                    passage_ids_by_index[len(qa_parts)] = h.source_id
                                _am_unit = f"[主动记忆] {h.title}\n{content}"
                                qa_parts.append(_am_unit)
                                part_meta.setdefault(_am_unit, (h.source_id, h.kind))
                            else:
                                _q_unit = f"[{h.kind}] {content}"
                                qa_parts.append(_q_unit)
                                part_meta.setdefault(_q_unit, (h.source_id, h.kind))
                        # 2026-08-16 数量控制 v3 (混合): 数量 N + 每维保底字符 FLOOR 双约束 (先到先停)
                        # 微集实测: 纯数量 6/6/3=61.0%, 4/4/4=62.0%, 均低于字符配额 63.0%
                        # — 纯数量下大卡仍吃总预算(4张大卡=8000)挤掉 QA 兜底。
                        # 混合: 小单元数量主导(4张卡), 大单元保底兜底(每维≥2000字符)。
                        _inj = self.config.get("inject") or {}
                        N_QA = int(_inj.get("qa", 4))
                        N_ANCHOR = int(_inj.get("anchor", 4))
                        N_TOPIC = int(_inj.get("topic", 4))
                        prefix = "[以下为与当前话题相关的过往对话/笔记片段；若信息不足，请如实说明，不要编造]"
                        sep = "\n\n"
                        # yin 是独立记忆维度：先取完整段落，再从总预算预留完整 unit。
                        # 两段整体放不下时退到一段；单段仍放不下则整块跳过，绝不切片。
                        yin_block = self._recall_yin_segments(query, embed_cfg, limit=2, q_emb=q_emb, deadline=deadline)
                        if yin_block and len(prefix) + len(sep) + len(yin_block) > MAX_INJECT_CHARS:
                            yin_block = self._recall_yin_segments(query, embed_cfg, limit=1, q_emb=q_emb, deadline=deadline)
                        if yin_block and len(prefix) + len(sep) + len(yin_block) > MAX_INJECT_CHARS:
                            logger.debug(
                                "prefetch_to_context_block: 单个完整 yin 块也超上限 (yin_len=%d, max=%d)",
                                len(yin_block), MAX_INJECT_CHARS,
                            )
                            yin_block = ""
                        yin_reserve = len(yin_block) + len(sep) if yin_block else 0
                        # 选择阶段就预留最终输出中的 prefix、完整 yin unit 和每个内容
                        # unit 前的分隔符；不能等选完后才二次跳过大卡。
                        budget = MAX_INJECT_CHARS - len(prefix) - yin_reserve
                        unit_sep_cost = len(sep)
                        seen_content_parts: set[str] = set()
                        c_qa: list[str] = []
                        c_anchor: list[str] = []
                        c_topic: list[str] = []
                        # 2026-08-18 follow-up FU3: 主循环用 selected 索引集
                        # 记录实际已选候选 (continue 跳过的候选不被记录),
                        # 弹性补充按 selected 排除已选项 — 避免主循环
                        # 选了小卡后, 弹性 fallback 又从 pool[len(cur):]
                        # 把同一卡加一次的重复 bug.
                        sel_qa: set[int] = set()
                        sel_anchor: set[int] = set()
                        sel_topic: set[int] = set()
                        # 贪心放入 — 整条 topic/anchor/qa 块作为一个 unit, 放不下就跳,
                        # 不切 body. (旧 floor 软预算只在 max_chars 未 override 时保留。)
                        #
                        # 2026-08-18 follow-up FU2: 超预算/超过 floor 的当前候选必须
                        # `continue` 跳过 (而不是 `break` 整个循环), 后续候选继续尝试.
                        # 仅"数量上限"才允许 `break`. 主循环对实际入选候选
                        # 记录其 pool 索引到 sel_* 集合, 弹性补充按 sel_*
                        # 显式排除已选项, 不会重复添加同一字符串.
                        for i, p in enumerate(qa_parts):
                            if len(c_qa) >= N_QA:
                                break
                            if p in seen_content_parts:
                                continue
                            if budget - (len(p) + unit_sep_cost) < 0:
                                continue  # 超预算 → 跳过本候选, 继续试下一个
                            if QA_FLOOR and sum(len(x) for x in c_qa) + len(p) > QA_FLOOR:
                                continue  # 超 floor → 跳过本候选, 继续试下一个
                            c_qa.append(p)
                            seen_content_parts.add(p)
                            sel_qa.add(i)
                            budget -= len(p) + unit_sep_cost
                        # Try the remaining space before borrowing from the QA
                        # tail. Keep the first selected QA unit in either case.
                        from .config_model import resolve_m2_option
                        if (
                            resolve_m2_option(self.config, "m2_qa_tail_reclaim", True)
                            and passage_ids_by_index
                            and sel_qa.isdisjoint(passage_ids_by_index)
                        ):
                            qa_tail = sorted(sel_qa, reverse=True)[:-1]
                            passage_order = sorted(
                                passage_ids_by_index,
                                key=lambda i: len(qa_parts[i]) + unit_sep_cost > budget,
                            )
                            for i in passage_order:
                                p = qa_parts[i]
                                if p in seen_content_parts:
                                    continue
                                cost = len(p) + unit_sep_cost
                                available = budget
                                released_indices: list[int] = []
                                for qa_index in qa_tail:
                                    if cost <= available:
                                        break
                                    available += len(qa_parts[qa_index]) + unit_sep_cost
                                    released_indices.append(qa_index)
                                if cost > available:
                                    logger.debug(
                                        "explicit memory passage exceeds remaining injection budget "
                                        "source_id=%s needed_chars=%d remaining_chars=%d reclaimable_chars=%d",
                                        passage_ids_by_index[i], cost, max(0, budget), available - budget,
                                    )
                                    continue
                                if released_indices:
                                    for qa_index in released_indices:
                                        seen_content_parts.remove(c_qa.pop())
                                        sel_qa.remove(qa_index)
                                    logger.debug(
                                        "explicit memory passage fitted by releasing QA tail "
                                        "source_id=%s needed_chars=%d remaining_chars=%d "
                                        "released_chars=%d released_units=%d",
                                        passage_ids_by_index[i], cost, budget,
                                        available - budget, len(released_indices),
                                    )
                                c_qa.append(p)
                                seen_content_parts.add(p)
                                sel_qa.add(i)
                                budget = available - cost
                                break
                        for i, p in enumerate(anchor_parts):
                            if len(c_anchor) >= N_ANCHOR:
                                break
                            if p in seen_content_parts:
                                continue
                            if budget - (len(p) + unit_sep_cost) < 0:
                                continue  # 超预算 → 跳过本候选, 继续试下一个
                            if ANCHOR_FLOOR and sum(len(x) for x in c_anchor) + len(p) > ANCHOR_FLOOR:
                                continue  # 超 floor → 跳过本候选, 继续试下一个
                            c_anchor.append(p)
                            seen_content_parts.add(p)
                            sel_anchor.add(i)
                            budget -= len(p) + unit_sep_cost
                        for i, p in enumerate(topic_parts):
                            if len(c_topic) >= N_TOPIC:
                                break
                            if p in seen_content_parts:
                                continue
                            if budget - (len(p) + unit_sep_cost) < 0:
                                continue  # 超预算 → 跳过本候选, 继续试下一个 (e.g. 大卡 → 小卡仍可入)
                            if TOPIC_FLOOR and sum(len(x) for x in c_topic) + len(p) > TOPIC_FLOOR:
                                continue  # 超 floor → 跳过本候选, 继续试下一个
                            c_topic.append(p)
                            seen_content_parts.add(p)
                            sel_topic.add(i)
                            budget -= len(p) + unit_sep_cost
                        # 弹性: 剩余预算按优先级补 (qa → anchor → topic).
                        # 2026-08-18 follow-up FU3: 不能用 pool[len(cur):] —
                        # pool/cur 是不同列表, len(cur) 不等于 pool 中实际
                        # 已选位置, 大卡 skip 后会把同一个已选小卡重复加入.
                        # 正确做法: 用 selected 索引集 (sel_*) 显式排除已选项,
                        # 并对超预算候选 continue (不阻断后续更小的候选).
                        if budget > 200:
                            for pool, cur, sel in [
                                (qa_parts, c_qa, sel_qa),
                                (anchor_parts, c_anchor, sel_anchor),
                                (topic_parts, c_topic, sel_topic),
                            ]:
                                for i, p in enumerate(pool):
                                    if i in sel:
                                        continue  # 排除主循环已选
                                    if p in seen_content_parts:
                                        continue  # 跨维度精确去重
                                    if budget - (len(p) + unit_sep_cost) < 0:
                                        continue  # 超预算 → 跳过本候选, 继续试下一个
                                    cur.append(p)
                                    sel.add(i)
                                    seen_content_parts.add(p)
                                    budget -= len(p) + unit_sep_cost
                        content_parts = c_qa + c_anchor + c_topic
                        if not content_parts and not yin_block:
                            return ""
                        # 选择阶段已经把 prefix/分隔符/完整 yin unit 计入 budget；这里保留
                        # MAX_INJECT_CHARS 作为最终拼接的硬上限。
                        planned_parts = [prefix] + content_parts
                        chosen: list[str] = []
                        running_len = 0
                        for unit in planned_parts:
                            unit_len = len(unit)
                            sep_cost = len(sep) if chosen else 0
                            if running_len + sep_cost + unit_len > MAX_INJECT_CHARS:
                                # 完整单元超过剩余预算 → 跳过, 不切字符串
                                logger.debug(
                                    "prefetch_to_context_block: 跳超额 unit (unit_len=%d, remain=%d)",
                                    unit_len, MAX_INJECT_CHARS - running_len,
                                )
                                if trace is not None and unit != prefix:
                                    _uid, _ = part_meta.get(unit, ("", ""))
                                    if _uid:
                                        try:
                                            fn = getattr(trace, "drop", None)
                                            if callable(fn):
                                                fn(_uid, "CHAR_BUDGET", stage="injection")
                                        except Exception:
                                            pass
                                continue
                            chosen.append(unit)
                            running_len += sep_cost + unit_len
                        if not chosen or (all(u == prefix for u in chosen) and not yin_block):
                            return ""
                        block = sep.join(chosen)
                        _yin_included = False
                        # yin: 已在选择阶段预留，作为一个完整 unit 放入；不再二次计算/切片。
                        if yin_block:
                            sep_cost = len(sep) if block else 0
                            if running_len + sep_cost + len(yin_block) <= MAX_INJECT_CHARS:
                                block = block + sep + yin_block
                                running_len += sep_cost + len(yin_block)
                                _yin_included = True
                            else:
                                logger.debug(
                                    "prefetch_to_context_block: 预留后的 yin 块仍无法放入 (yin_len=%d, remain=%d)",
                                    len(yin_block), MAX_INJECT_CHARS - running_len,
                                )
                        if trace is not None:
                            _inj_fn = getattr(trace, "injection_position", None)
                            _inj_done = getattr(trace, "inject", None)
                            _pos = 0
                            _off = 0
                            for _ci, _cunit in enumerate(chosen):
                                if _ci > 0:
                                    _off += len(sep)
                                if _cunit != prefix:
                                    _pos += 1
                                    _uid, _ukind = part_meta.get(_cunit, ("anchor", "anchor"))
                                    if callable(_inj_fn):
                                        try:
                                            _inj_fn(_uid, position=_pos, char_offset=_off, char_len=len(_cunit), unit_kind=_ukind)
                                        except Exception:
                                            pass
                                    if _uid and _uid != "anchor" and callable(_inj_done):
                                        try:
                                            _inj_done(_uid, char_count=len(_cunit))
                                        except Exception:
                                            pass
                                _off += len(_cunit)
                            if _yin_included and callable(_inj_fn):
                                try:
                                    _inj_fn("yin", position=_pos + 1, char_offset=_off + len(sep), char_len=len(yin_block), unit_kind="yin")
                                except Exception:
                                    pass
                        # 2026-08-26: 图谱关联提示已砍 (三轮消融 A−B=+0.010 p≈0.79 不显著,
                        # 语义图与主召回结构性冗余) — 见 docs/graph-ablation-20260825.md。
                        # 表 v3_graph_edges/nodes 保留离线分析用, 召回链路不再注入。
                        return block
                    logger.debug("prefetch_to_context_block: recall_pool 空, 直接返回空")
                    return ""
                except PrefetchDeadlineExceeded:
                    raise
                except ValueError:
                    raise
                except Exception as _me:
                    logger.debug("prefetch_to_context_block recall_pool 失败, 落旧路: %s", str(_me)[:100])
        except PrefetchDeadlineExceeded:
            _rollback_dedupe_state()
            raise
        except ValueError:
            raise
        except Exception:
            pass
        # 旧路兜底
        try:
            cfg = self.config
            embed_cfg = _v3core().safe_embed_cfg(cfg)
            q_emb = None
            if embed_cfg is not None:
                if deadline is None:
                    q_emb = _v3core().call_query_embedding(query, embed_cfg, cache=True)
                else:
                    deadline.check(context="legacy context embedding")
                    q_emb = _v3core().call_query_embedding(
                        query, embed_cfg,
                        cache=True,
                        timeout=max(0.001, min(3.0, deadline.remaining())),
                        retries=0,
                    )
            index = self.store.get_index()
            return _v3core().prefetch_to_context_block(
                query, 5, cfg, index.get("files", {}), self.pg, q_emb,
                pg_was_connected=self._pg_was_connected, is_new_session=is_new,
                core=self, max_chars=max_chars, deadline=deadline,
            )
        except PrefetchDeadlineExceeded:
            _rollback_dedupe_state()
            raise

    def _attach_qa_timestamps(self, body: str, conn: Any = None, *, deadline=None) -> str:
        """v2 时间戳回填 (2026-08-14) — 主题卡 body 的 QA id 引用附加日期

        conv-50:0 案例: body 引用 [5904] 但无日期 → 模型看到消息文本无法做时间推断。
        代码级修复 (不赌 LLM 提炼): [5904] → [5904 @2023-04-20]。
        失败/无引用原样返回。
        """
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="QA timestamp")
        pg = bind_store_deadline(self.pg, deadline)
        try:
            if not body or "[" not in body or not pg:
                return body
            if deadline is None and not pg.is_connected():
                return body
            ids = [int(m) for m in re.findall(r"\[(\d{3,7})\]", body)]
            if not ids:
                return body

            if conn is not None:
                with conn.cursor() as cur:
                    placeholders = ",".join(["%s"] * len(ids))
                    cur.execute(
                        f"SELECT id, timestamp FROM qa_pairs WHERE id IN ({placeholders})",
                        ids,
                    )
                    ts_map = {r[0]: r[1] for r in cur.fetchall()}
                if not ts_map:
                    return body

                def _rep(m):
                    i = int(m.group(1))
                    ts = ts_map.get(i)
                    if ts:
                        return f"[{i} @{str(ts)[:10]}]"
                    return m.group(0)

                return re.sub(r"\[(\d{3,7})\]", _rep, body)

            with _v3core()._lease_pg_store(pg, deadline=deadline) as leased_conn:
                if not leased_conn:
                    return body
                with leased_conn.cursor() as cur:
                    placeholders = ",".join(["%s"] * len(ids))
                    cur.execute(
                        f"SELECT id, timestamp FROM qa_pairs WHERE id IN ({placeholders})",
                        ids,
                    )
                    ts_map = {r[0]: r[1] for r in cur.fetchall()}
                if not ts_map:
                    return body

                def _rep(m):
                    i = int(m.group(1))
                    ts = ts_map.get(i)
                    if ts:
                        return f"[{i} @{str(ts)[:10]}]"
                    return m.group(0)

                return re.sub(r"\[(\d{3,7})\]", _rep, body)
        except PrefetchDeadlineExceeded:
            raise
        except Exception:
            return body

    def _anchor_expand(self, query: str, embed_cfg: dict, q_emb: list, *, deadline=None) -> list[str]:
        """v1.3 锚点展开（印→卡判断层→卡关联QA）+ v1.4 句子级优先（note_segments）

        2026-08-15 v1.4: 命中粒度从整版印细化到印的一句话 — query 向量命中
        note_segments（[#N] 切分的句/事件段），段带 qa_id（生成时绑定的来源）→
        topic_entries 反向查卡 → 精准展开。段命中不足/无表回退整版路径（v1.3）。
        """
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="anchor expand")
        pg = bind_store_deadline(self.pg, deadline)
        try:
            if not pg or (deadline is None and not pg.is_connected()) or not q_emb:
                return []
            with _v3core()._lease_pg_store(pg, deadline=deadline) as conn:
                if not conn:
                    return []
                cur = conn.cursor()
                # ── v1.4: 句子级优先 ──
                # The production snapshot may legitimately predate this
                # optional table.  Probe it once per Core, then keep the same
                # v1.3 fallback without paying a failed round-trip each query.
                segs = []
                if getattr(self, "_note_segments_available", None) is not False:
                    try:
                        cur.execute(
                            "SELECT id, note_id, version, ref_no, qa_id, text, "
                            "embedding <=> %s::vector AS d FROM note_segments "
                            "WHERE embedding IS NOT NULL AND text IS NOT NULL "
                            "ORDER BY embedding <=> %s::vector LIMIT 4",
                            (q_emb, q_emb),
                        )
                        segs = cur.fetchall()
                        self._note_segments_available = True
                    except PrefetchDeadlineExceeded:
                        raise
                    except Exception as _note_segments_error:
                        if (
                            type(_note_segments_error).__name__ == "UndefinedTable"
                            or getattr(_note_segments_error, "pgcode", None) == "42P01"
                        ):
                            self._note_segments_available = False
                if segs:
                    parts: list[str] = []
                    used_notes: set[int] = set()
                    used_cards: set[str] = set()
                    for seg_id, note_id, version, ref_no, qa_id, text, dist in segs:
                        if dist is None or dist > 0.55:  # 句级向量距离更近 (短文本)
                            continue
                        if note_id in used_notes and qa_id is None:
                            continue
                        used_notes.add(note_id)
                        # 1. 段原文 (浓缩叙事锚点)
                        if qa_id:
                            cur.execute(
                                "SELECT timestamp FROM qa_pairs WHERE id = %s", (qa_id,))
                            row = cur.fetchone()
                            ts_str = str(row[0])[:19] if row and row[0] else ""
                            parts.append(f"[印句] [{ts_str}] {text}")
                        else:
                            parts.append(f"[印句] {text}")
                        # 2. 段来源 QA → 关联主题卡 (推理前置层: 卡 body = 跨轮浓缩关联知识)
                        if qa_id:
                            cur.execute(
                                "SELECT DISTINCT topic_id FROM topic_entries "
                                "WHERE topic_id LIKE 't_%%' AND question = ("
                                "SELECT question FROM qa_pairs WHERE id = %s) LIMIT 2",
                                (qa_id,),
                            )
                            tids = [r[0] for r in cur.fetchall()]
                            for tid in tids:
                                if tid in used_cards:
                                    continue
                                used_cards.add(tid)
                                cur.execute(
                                    "SELECT title, body FROM topics WHERE topic_id = %s", (tid,))
                                row = cur.fetchone()
                                if not row or not row[1]:
                                    continue
                                # 卡 body 全文 (跨轮关联的推理产物 — 核心注入)
                                parts.append(
                                    f"━━━ {row[0]} ━━━\n{self._attach_qa_timestamps(row[1], conn=conn, deadline=deadline)}")
                                # 3. 卡关联 QA (entries): 按与 query 相关度取, 不是 seq 前4
                                #    (卡跨轮累积, seq 前4=最早轮次旧事实 — 时间错位)
                                from .tokenizer import build_query_tokens as _bqt
                                _terms = [t for t in _bqt(query) if len(t) >= 2][:6]
                                cur.execute(
                                    "SELECT question, answer, timestamp FROM topic_entries "
                                    "WHERE topic_id = %s AND question <> ''", (tid,))
                                ent_rows = cur.fetchall()
                                if _terms and ent_rows:
                                    scored = []
                                    for q, a, ts in ent_rows:
                                        s = sum(1 for t in _terms if t in f"{q or ''} {a or ''}".lower())
                                        if s > 0:
                                            scored.append((s, q, a, ts))
                                    scored.sort(key=lambda x: -x[0])
                                    for s, q, a, ts in scored[:3]:
                                        ts2 = str(ts)[:19] if ts else ""
                                        parts.append(f"[qa] [{ts2}] Q: {q}\nA: {a}")
                                elif ent_rows:
                                    # 无词命中 → 取时间跨度代表 (首/尾各1)
                                    for q, a, ts in [ent_rows[0], ent_rows[-1]]:
                                        if not (q or "").strip():
                                            continue
                                        ts2 = str(ts)[:19] if ts else ""
                                        parts.append(f"[qa] [{ts2}] Q: {q}\nA: {a}")
                        # 4. 段来源 QA 原文 (本轮细节 + 时间戳)
                        if qa_id:
                            cur.execute(
                                "SELECT question, answer, timestamp FROM qa_pairs WHERE id = %s",
                                (qa_id,))
                            row = cur.fetchone()
                            if row and (row[0] or "").strip():
                                ts2 = str(row[2])[:19] if row[2] else ""
                                parts.append(f"[qa] [{ts2}] Q: {row[0]}\nA: {row[1]}")
                    # 5. 范围 QA 精准补漏 (v1.4.2 2026-08-15): 卡管跨轮主题, 一次性事件
                    #    (museum 案例) 不在卡 entries — 范围原文是唯一来源。但不全倒:
                    #    按 query 关键词筛选命中 QA 优先 (精准补漏, 预算内 top 8)。
                    note_ids = list(used_notes)[:2]
                    for nid in note_ids:
                        cur.execute(
                            "SELECT links::text FROM observation_notes WHERE id = %s", (nid,))
                        _row = cur.fetchone()
                        if not _row:
                            continue
                        _links = json.loads(_row[0] or "[]")
                        _qa_link = next((l for l in _links if l.get("kind") == "qa"), None)
                        if not _qa_link or not _qa_link.get("first") or not _qa_link.get("last"):
                            continue
                        cur.execute(
                            "SELECT id, question, answer, timestamp FROM qa_pairs "
                            "WHERE id BETWEEN %s AND %s ORDER BY id",
                            (_qa_link["first"], _qa_link["last"]))
                        _rows = cur.fetchall()
                        if not _rows:
                            continue
                        from .tokenizer import build_query_tokens as _bqt2
                        _t2 = [t for t in _bqt2(query) if len(t) >= 2][:8]
                        _scored = []
                        for qid, q, a, ts in _rows:
                            if not (q or "").strip():
                                continue
                            if _t2:
                                s = sum(1 for t in _t2 if t in f"{q or ''} {a or ''}".lower())
                            else:
                                s = 1
                            _scored.append((s, qid, q, a, ts))
                        _scored.sort(key=lambda x: -x[0])
                        for s, qid, q, a, ts in _scored[:8]:
                            if s <= 0:
                                continue
                            ts3 = str(ts)[:19] if ts else ""
                            parts.append(f"[qa] [{ts3}] Q: {q}\nA: {a}")
                    if parts:
                        return parts
                # ── v1.3 整版路径（句子级无命中/无表时）──
                from .tokenizer import build_query_tokens
                # 1. 向量召回印 top2 (observation_notes 全文向量, cosine distance)
                cur.execute(
                    "SELECT id, version, content, links::text, embedding <=> %s::vector AS d "
                    "FROM observation_notes WHERE embedding IS NOT NULL "
                    "ORDER BY embedding <=> %s::vector LIMIT 2",
                    (q_emb, q_emb),
                )
                notes = cur.fetchall()
                # v1.1 (2026-08-14): 停用词过滤 — what/does/her/as 等制造假命中,
                # 证据被同分挤出 top3 (conv-44:49 实锤: pets 证据排第4被丢)
                _STOP = {"what","does","her","as","when","who","where","how","was","were",
                         "is","are","did","have","has","do","the","a","an","and","or","of",
                         "to","in","on","at","for","with","your","you","their","they","she",
                         "he","it","its","that","this","these","those","not","his","him",
                         "our","we","can","could","would","will","been","being","about",
                         "there","why","which","than","then","from","into","out","over",
                         "again","once","here","all","any","both","each","few","more",
                         "most","other","some","such","only","own","same","so","too","very"}
                terms = [t for t in build_query_tokens(query) if len(t) >= 2 and t not in _STOP][:8]
                parts: list[str] = []
                for nid, version, content, links_txt, dist in notes:
                    # 阈值: 印是 3500-4300 字全文向量, 短 query 距离天然大
                    # (生产中文实测最相关 0.62-0.64, 实验英文 0.33) — 放宽到 0.70, 质量靠 QA 关键词裁剪
                    if dist is None or dist > 0.70:
                        continue
                    try:
                        links = json.loads(links_txt or "[]")
                    except Exception:
                        links = []
                    qa_link = next((l for l in links if l.get("kind") == "qa"), None)
                    tp_link = next((l for l in links if l.get("kind") == "topics"), None)
                    got = 0
                    # v1.2 (2026-08-14 用户纠正): 三段链式传播 — 印命中 → 主题卡判断层
                    # → 主题卡 body 引用的 QA 展开 (不是范围全量倒灌 = 跳过卡判断 = 偷懒)
                    # 卡 body 的 [QA id] 引用是 LLM 提炼时判断过的"相关 QA" — 精准收敛,
                    # 展开量 4-8 条/卡, 预算可控; 卡无引用时回退范围兜底 (少数场景)。
                    if tp_link:
                        tids = [t for t in (tp_link.get("topic_ids") or []) if t][:2]
                        ref_ids: list[int] = []
                        # [#N] 是观察者卡 body 的段内序号引用 → 映射到范围第 N 条 QA
                        # (2026-08-14: 不能用 first+N-1 — 范围 id 可能有空洞(其他会话穿插),
                        #  必须取范围内实际有序 id 列表再按序号取)
                        seq_ids: list[int] = []
                        if qa_link and qa_link.get("first") and qa_link.get("last"):
                            cur.execute(
                                "SELECT id FROM qa_pairs WHERE id BETWEEN %s AND %s ORDER BY id",
                                (qa_link["first"], qa_link["last"]),
                            )
                            seq_ids = [r[0] for r in cur.fetchall()]
                        for tid in tids:
                            cur.execute(
                                "SELECT title, body FROM topics WHERE topic_id = %s", (tid,),
                            )
                            row = cur.fetchone()
                            if not row or not row[1]:
                                continue
                            # 卡 body 时间戳回填 (v2) + 收集 QA 引用
                            body_ts = self._attach_qa_timestamps(row[1], conn=conn, deadline=deadline)
                            parts.append(f"━━━ {row[0]} ━━━\n{body_ts}")
                            got += 1
                            # v1.3 (2026-08-14): 卡→QA 关联优先用 topic_entries (代码向量匹配,
                            # 8/7 方案A — obs:xxx:vector:0.6x 可靠); [#N] 解析降为兜底。
                            # 评测库 8/14 建库漏拷 entries 导致评测环境断链 — 已补拷 4240 条。
                            cur.execute(
                                "SELECT question, answer, timestamp FROM topic_entries "
                                "WHERE topic_id = %s AND question <> '' ORDER BY seq LIMIT 6",
                                (tid,),
                            )
                            ent_rows = cur.fetchall()
                            if ent_rows:
                                for q, a, ts in ent_rows:
                                    if not (q or "").strip():
                                        continue
                                    ts_str = str(ts)[:19] if ts else ""
                                    parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                                    got += 1
                                continue  # entries 已覆盖, 不解析 [#N]
                            # 兜底: 无 entries → 解析卡 body [#N] 段内序号
                            if seq_ids:
                                for m in re.finditer(r"\[#(\d+)\]", row[1]):
                                    n = int(m.group(1))
                                    if 1 <= n <= len(seq_ids):
                                        ref_ids.append(seq_ids[n - 1])
                            # 格式2: [数字] 直接 QA id (聚簇卡格式)
                            ref_ids += [int(m) for m in re.findall(r"\[(\d{3,7})\]", row[1])]
                        if ref_ids:
                            ref_ids = list(dict.fromkeys(ref_ids))[:12]
                            ph = ",".join(["%s"] * len(ref_ids))
                            cur.execute(
                                f"SELECT id, question, answer, timestamp FROM qa_pairs "
                                f"WHERE id IN ({ph}) ORDER BY id", ref_ids,
                            )
                            for qid, q, a, ts in cur.fetchall():
                                if not (q or "").strip():
                                    continue
                                ts_str = str(ts)[:19] if ts else ""
                                parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                                got += 1
                            # v1.2.1 (2026-08-14): 卡引用展开后, 范围 QA 补充 (证据保底)
                            # Calvin Tokyo 案例: 证据 5921 不在命中印范围(6022-6051) — 印命中
                            # 是话题相关而非证据所在段。卡引用(LLM判断) + 范围(印提炼来源)
                            # 合并注入, 预算内由主路径 total_len 截断, 卡引用优先。
                            if qa_link and qa_link.get("first") and qa_link.get("last"):
                                cur.execute(
                                    "SELECT id, question, answer, timestamp FROM qa_pairs "
                                    "WHERE id BETWEEN %s AND %s AND id NOT IN ("
                                    + ",".join(["%s"] * len(ref_ids)) + ") ORDER BY id",
                                    [qa_link["first"], qa_link["last"]] + ref_ids,
                                )
                                for qid, q, a, ts in cur.fetchall():
                                    if not (q or "").strip():
                                        continue
                                    ts_str = str(ts)[:19] if ts else ""
                                    parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                                    got += 1
                        else:
                            # 兜底: 卡无 QA 引用 → 范围全量 (卡没提炼出关联时, 宁全勿漏)
                            if qa_link and qa_link.get("first") and qa_link.get("last"):
                                cur.execute(
                                    "SELECT id, question, answer, timestamp FROM qa_pairs "
                                    "WHERE id BETWEEN %s AND %s ORDER BY id",
                                    (qa_link["first"], qa_link["last"]),
                                )
                                for qid, q, a, ts in cur.fetchall():
                                    if not (q or "").strip():
                                        continue
                                    ts_str = str(ts)[:19] if ts else ""
                                    parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                                    got += 1
                    elif qa_link and qa_link.get("first") and qa_link.get("last"):
                        # 无 topics 链接的印 → 范围兜底
                        cur.execute(
                            "SELECT id, question, answer, timestamp FROM qa_pairs "
                            "WHERE id BETWEEN %s AND %s ORDER BY id",
                            (qa_link["first"], qa_link["last"]),
                        )
                        for qid, q, a, ts in cur.fetchall():
                            if not (q or "").strip():
                                continue
                            ts_str = str(ts)[:19] if ts else ""
                            parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                            got += 1
                    # 4. 印段本身 (前 600 字) — 只有该印有展开内容时才附带, 防噪声
                    if content and got > 0:
                        parts.append(f"━━━ 印({version}) ━━━\n{content[:600]}")
                return parts
        except PrefetchDeadlineExceeded:
            raise
        except Exception:
            return []

    def _graph_related_hint(self, hits: list) -> str:
        """[RETIRED 2026-08-26] 图谱关联提示已砍 (三轮消融不显著, 语义图与主召回冗余)。

        保留空壳方法: 测试桩 patch.object(core, "_graph_related_hint") 仍引用此名,
        删方法会让旧测试 AttributeError。返回空串 = 召回链路不再有图谱注入。
        复活路径 (观察者提炼时顺带输出关联卡) 见 docs/graph-ablation-20260825.md。
        """
        return ""


    # ── 统一注入 ──

    def get_injector(self, strategy: str | None = None) -> MemoryInjector:
        """获取统一注入器（lazy init）

        Args:
            strategy: 可选, 覆盖默认 strategy (首次创建时生效)
        """
        if self._injector is None:
            self._injector = _v3core().MemoryInjector(self, strategy=strategy or "identity_first")
        return self._injector

    def build_memory_context(self, query: str = "", strategy: str | None = None,
                             session_id: str = "", *, deadline=None) -> str:
        """统一注入入口——替换手动调 prefetch + system_prompt_block

        Args:
            query: 当前场景的查询 (空串=仅身份锚点)
            strategy: 可选, 临时指定注入策略
            session_id: 可选, 当前 session id — 用于首轮召回幂等。
                        同一 session_id 在 reset 之前只做一次首轮召回注入。
                        旧调用不传 session_id 时行为保持兼容。

        Returns:
            合并后的注入字符串 (identity + recall + 首轮召回)
        """
        deadline = coerce_deadline(deadline)
        session_id = session_id or getattr(self, "_active_session_id", "")
        read_context = _v3core().recall_read_context(getattr(self, "config", None), session_id=session_id)
        _t0 = _v3core().time.monotonic()
        _inj_ref = None
        _raw_trace = None
        _trace_sink = None
        _char_budget = 10000
        try:
            from .delivery_baseline import create_delivery_trace
            from .injector import _read_max_chars

            _char_budget = _read_max_chars(self)
            _raw_trace, _trace_sink = create_delivery_trace(max_chars=_char_budget)
        except Exception:
            _raw_trace = None
            _trace_sink = None

        def _record_delivery(*, delivered_chars: int, timed_out: bool = False, timeout_context: str = "") -> None:
            try:
                from .delivery_baseline import build_receipt_from_trace, get_delivery_baseline_tracker

                _derived_status = {}
                _supp_degraded = False
                if _inj_ref is not None:
                    _derived_status = getattr(_inj_ref, "last_derived_context_status", None) or {}
                    _supp_degraded = bool(getattr(_inj_ref, "last_suppression_degraded", False))
                if not _derived_status:
                    _derived_status = getattr(self, "_derived_context_status", None) or {}
                _host_val = ""
                if read_context is not None:
                    _host_val = str(getattr(read_context, "host", "") or "")
                _rec = build_receipt_from_trace(
                    _raw_trace,
                    session_id=session_id,
                    entry_point="prefetch_to_context_block" if read_context is not None else "build_memory_context",
                    host=_host_val,
                    strategy=str(strategy or getattr(_inj_ref, "_strategy", "") or ""),
                    scope_mode="scoped" if read_context is not None else "unscoped",
                    char_budget=_char_budget,
                    delivered_chars=delivered_chars,
                    derived_context_status=_derived_status,
                    suppression_degraded=_supp_degraded,
                    timed_out=timed_out,
                    timeout_context=timeout_context,
                    elapsed_ms=(_v3core().time.monotonic() - _t0) * 1000.0,
                )
                get_delivery_baseline_tracker().record(_rec)
            except Exception:
                pass

        with self._user_recall_priority():
            try:
                if deadline is not None:
                    deadline.check(context="build_memory_context")
                if read_context is not None:
                    checkpoint_id = ""
                    checkpoint_block = ""
                    sctx = self.get_session_context(session_id, create=True) if session_id else None
                    _cfg_obj = getattr(self, "_config", None) or getattr(self, "config", None)
                    _pf_obj = _cfg_obj.get("prefetch") if isinstance(_cfg_obj, dict) else getattr(_cfg_obj, "prefetch", None)
                    _cp_enabled = True
                    if _pf_obj is not None:
                        _cp_enabled = bool(
                            _pf_obj.get("include_session_checkpoint", True)
                            if isinstance(_pf_obj, dict)
                            else getattr(_pf_obj, "include_session_checkpoint", True)
                        )
                    if _cp_enabled and session_id and callable(getattr(self, "get_latest_session_checkpoint", None)):
                        try:
                            raw_cp = self.get_latest_session_checkpoint(
                                session_id,
                                project_id=read_context.project_id,
                                agent_id=read_context.agent_id,
                            )
                        except Exception:
                            raw_cp = None
                        if isinstance(raw_cp, dict):
                            cp_id_cand = str(raw_cp.get("checkpoint_id") or "").strip()
                            last_cp_id = (
                                sctx.injection_dedupe.get("last_checkpoint_id", "")
                                if sctx is not None and hasattr(sctx, "injection_dedupe")
                                else ""
                            )
                            if cp_id_cand and cp_id_cand != last_cp_id:
                                try:
                                    from .session_checkpoint import SessionCheckpoint
                                    formatted_cp = SessionCheckpoint.from_dict(raw_cp).format_context_block(
                                        max_chars=min(1800, _char_budget)
                                    )
                                except Exception:
                                    formatted_cp = ""
                                if formatted_cp and len(formatted_cp) <= _char_budget:
                                    checkpoint_id = cp_id_cand
                                    checkpoint_block = formatted_cp

                    recall_budget = _char_budget
                    if checkpoint_block:
                        recall_budget = max(0, _char_budget - len(checkpoint_block) - 2)

                    recall_block = ""
                    _scoped_timed_out = False
                    _scoped_timeout_ctx = ""
                    if query and query.strip() and recall_budget > 0:
                        try:
                            try:
                                recall_block = self.prefetch_to_context_block(
                                    query, session_id, max_chars=recall_budget,
                                    deadline=deadline, read_context=read_context,
                                    trace=_trace_sink,
                                )
                            except TypeError:
                                try:
                                    recall_block = self.prefetch_to_context_block(
                                        query, session_id, deadline=deadline, read_context=read_context,
                                        trace=_trace_sink,
                                    )
                                except TypeError:
                                    recall_block = self.prefetch_to_context_block(
                                        query, session_id, deadline=deadline, read_context=read_context,
                                    )
                        except PrefetchDeadlineExceeded as _sp_pde:
                            if checkpoint_block:
                                recall_block = ""
                                _scoped_timed_out = True
                                _scoped_timeout_ctx = str(getattr(_sp_pde, "context", "") or "")
                                logger.warning(
                                    "build_memory_context (scoped): 召回超时 (context=%s); 降级交付任务检查点",
                                    _scoped_timeout_ctx or "-",
                                )
                            else:
                                raise

                    chosen_scoped: list[str] = []
                    if checkpoint_block:
                        chosen_scoped.append(checkpoint_block)
                    if recall_block:
                        sep_cost = 2 if chosen_scoped else 0
                        if sep_cost + len(recall_block) <= _char_budget - sum(len(p) for p in chosen_scoped):
                            chosen_scoped.append(recall_block)

                    _out = "\n\n".join(chosen_scoped)
                    if checkpoint_block and checkpoint_block in chosen_scoped and checkpoint_id:
                        if sctx is not None and hasattr(sctx, "injection_dedupe"):
                            sctx.injection_dedupe["last_checkpoint_id"] = checkpoint_id
                        if _trace_sink is not None:
                            if recall_block and recall_block in chosen_scoped:
                                _shift_fn = getattr(_trace_sink, "shift_injection_offsets", None)
                                if callable(_shift_fn):
                                    try:
                                        _shift_fn(len(checkpoint_block) + 2)
                                    except Exception:
                                        pass
                            _inj_pos_fn = getattr(_trace_sink, "injection_position", None)
                            if callable(_inj_pos_fn):
                                try:
                                    _inj_pos_fn(
                                        "checkpoint",
                                        position=0,
                                        char_offset=0,
                                        char_len=len(checkpoint_block),
                                        unit_kind="checkpoint",
                                    )
                                except Exception:
                                    pass
                    _record_delivery(
                        delivered_chars=len(_out or ""),
                        timed_out=_scoped_timed_out,
                        timeout_context=_scoped_timeout_ctx,
                    )
                    return _out
                if strategy is not None:
                    # 临时策略, 不影响 injector 内部缓存
                    _inj_ref = _v3core().MemoryInjector(self, strategy=strategy)
                else:
                    _inj_ref = self.get_injector()
                _call_kw: dict[str, Any] = {"session_id": session_id}
                if deadline is not None:
                    _call_kw["deadline"] = deadline
                if _trace_sink is not None:
                    _call_kw["trace"] = _trace_sink
                try:
                    _out = _inj_ref.build_context(query, **_call_kw)
                except TypeError:
                    _call_kw.pop("trace", None)
                    _out = _inj_ref.build_context(query, **_call_kw)
                _inj_timed_out = bool(getattr(_inj_ref, "last_recall_timed_out", False))
                _inj_timeout_ctx = (
                    str(getattr(_inj_ref, "last_recall_timeout_context", "") or "")
                    if _inj_timed_out
                    else ""
                )
                _record_delivery(
                    delivered_chars=len(_out or ""),
                    timed_out=_inj_timed_out,
                    timeout_context=_inj_timeout_ctx,
                )
                return _out
            except PrefetchDeadlineExceeded as _pde:
                _record_delivery(
                    delivered_chars=0,
                    timed_out=True,
                    timeout_context=str(getattr(_pde, "context", "") or ""),
                )
                raise

    def get_delivery_baseline(self, *, session_id: str = "*", limit: int = 10) -> dict:
        """Return sanitized recent delivery receipts and aggregate summary."""
        from .delivery_baseline import get_delivery_baseline_tracker

        sid = str(session_id or "*").strip() or "*"
        tracker = get_delivery_baseline_tracker()
        return {
            "success": True,
            "session_id": sid,
            "summary": tracker.summary(session_id=sid, window=50),
            "recent": tracker.recent(session_id=sid, limit=limit),
        }

    def reset_injector(self, session_id: str | None = None) -> None:
        """Reset injection dedupe for one session (or the active legacy session)."""
        if self._injector is not None:
            self._injector.reset(session_id=session_id)

    def get_message_context(self, source_id: str, read_context: Any = None) -> str:
        """按 source_id 取原文 — PG 优先, 文件兜底"""
        import json as _json
        cfg = getattr(self, "_config", None) or getattr(self, "config", None) or {}
        if read_context is None:
            active_sid = str(getattr(self, "_active_session_id", "") or "").strip()
            read_context = _v3core().recall_read_context(cfg, session_id=active_sid)
        is_scoped = read_context is not None and not getattr(read_context, "unrestricted", False)
        if self.pg:
            try:
                if read_context is not None:
                    result = self.pg.get_message_context(source_id, read_context=read_context)
                else:
                    result = self.pg.get_message_context(source_id)
                if result:
                    return _json.dumps({"success": True, "source_id": source_id, "content": result["content"], "metadata": result["metadata"]}, ensure_ascii=False)
            except Exception:
                pass
            try:
                if read_context is not None:
                    row = self.pg.get_card_by_source_id(source_id, read_context=read_context)
                else:
                    row = self.pg.get_card_by_source_id(source_id)
                if row:
                    return _json.dumps({"success": True, "source_id": source_id, "content": row.get("content", ""), "metadata": {}}, ensure_ascii=False)
            except Exception:
                pass
        if not is_scoped:
            try:
                from .j_writer import get_message_context as j_get
                result = j_get(source_id, cfg)
                if result:
                    return _json.dumps({"success": True, "source_id": source_id, "session_id": result["session_id"], "content": result["content"]}, ensure_ascii=False)
            except Exception:
                pass
        return _json.dumps({"success": False, "error": f"source_id 未找到: {source_id}"}, ensure_ascii=False)

