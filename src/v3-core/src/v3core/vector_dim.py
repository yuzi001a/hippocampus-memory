"""Configurable embedding vector dimensions for Hippocampus DDL and validation.

Default remains 1024 (``BAAI/bge-m3``). When ``dim == 1024``, DDL rendering
returns the canonical SQL verbatim. For other valid dimensions (``32..4096``),
``VECTOR(1024)`` is rewritten to ``VECTOR(<dim>)``, and IVFFlat indexes are
stripped above pgvector's 2000-dim limit while keeping all B-tree / GIN indexes.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

DEFAULT_VECTOR_DIM = 1024
MIN_VECTOR_DIM = 32
MAX_IVFFLAT_DIM = 2000
MAX_VECTOR_DIM = 4096

_VECTOR_1024_RE = re.compile(r"\bVECTOR\s*\(\s*1024\s*\)", re.IGNORECASE)
_IVFFLAT_BLOCK_RE = re.compile(
    r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+[\w.\"]+\s+ON\s+[\w.\"]+"
    r"[^;]*?\bUSING\s+ivfflat\b[^;]*;",
    re.IGNORECASE | re.DOTALL,
)


def validate_vector_dim(dim: Any) -> int:
    """Validate configured embedding dimension (``32..4096``, never bool)."""
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise ValueError(f"embed_dim 必须为整数 (收到 {dim!r})")
    if dim < MIN_VECTOR_DIM or dim > MAX_VECTOR_DIM:
        raise ValueError(
            f"embed_dim={dim} 超出允许范围 [{MIN_VECTOR_DIM}, {MAX_VECTOR_DIM}]"
        )
    return int(dim)


def render_ddl_for_vector_dim(sql: str, dim: int = DEFAULT_VECTOR_DIM) -> str:
    """Render canonical DDL for ``dim``; returns ``sql`` verbatim when ``dim == 1024``."""
    target = validate_vector_dim(dim)
    if target == DEFAULT_VECTOR_DIM:
        return sql
    rendered = _VECTOR_1024_RE.sub(f"VECTOR({target})", sql)
    if target > MAX_IVFFLAT_DIM:
        rendered = _IVFFLAT_BLOCK_RE.sub(
            f"-- [vector_dim={target} > {MAX_IVFFLAT_DIM}] IVFFlat index skipped (pgvector limit)",
            rendered,
        )
    return rendered


def validate_embedding_vector(vec: Sequence[float], expected_dim: int) -> None:
    """Fail closed when a returned embedding vector length mismatches ``expected_dim``."""
    target = validate_vector_dim(expected_dim)
    actual = len(vec) if vec is not None else 0
    if actual != target:
        raise ValueError(
            f"embedding 维度不匹配: expected={target}, actual={actual}"
        )


__all__ = [
    "DEFAULT_VECTOR_DIM",
    "MIN_VECTOR_DIM",
    "MAX_IVFFLAT_DIM",
    "MAX_VECTOR_DIM",
    "validate_vector_dim",
    "render_ddl_for_vector_dim",
    "validate_embedding_vector",
]
