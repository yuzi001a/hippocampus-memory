"""Token-aware vector projection for a single explicit memory."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .embed_chunks import (
    DEFAULT_SAFETY_MARGIN,
    EmbedChunk,
    _encode_field_offsets,
    _split_field_with_offsets,
    aggregate_parent_embedding,
    safe_token_target,
)

CHUNK_TABLE = "public.explicit_memory_embedding_chunks"
REPRESENTATION_VERSION = "explicit-memory-v1"
# Smaller passages improve the granularity of recall for a long source.
_PASSAGE_TARGET = 2048


@dataclass(frozen=True)
class ExplicitEmbeddingPlan:
    token_count: int | None
    safe_target: int
    chunks: list[EmbedChunk]


def plan_explicit_embedding(
    content: str, config: dict, *, tokenizer_override=None,
) -> ExplicitEmbeddingPlan:
    """Leave short content whole and split long content on real token offsets."""
    target = safe_token_target(
        config, safety_margin=config.get("chunk_safety_margin", DEFAULT_SAFETY_MARGIN),
    )
    # A byte bound plus special-token allowance proves a small input fits.
    # Borderline inputs and every emitted chunk are measured by the tokenizer.
    if len(content.encode("utf-8")) + 4 <= target:
        return ExplicitEmbeddingPlan(None, target, [])

    offsets, real = _encode_field_offsets(content, config, tokenizer_override=tokenizer_override)
    if len(offsets) <= target:
        return ExplicitEmbeddingPlan(len(offsets), target, [])

    spans = _split_field_with_offsets(
        "content", content, offsets=offsets, is_real=real,
        target_tokens=min(target, _PASSAGE_TARGET), starting_chunk_index=0,
    )
    if len(spans) < 2 or "".join(span.text for span in spans) != content:
        raise ValueError("explicit memory chunks do not cover the source")

    chunks = []
    for span in spans:
        # Token offsets originate in the whole source. Re-encode each passage
        # on its own because sending a slice can change its boundary tokens.
        chunk_offsets, _ = _encode_field_offsets(
            span.embed_text, config, tokenizer_override=tokenizer_override,
        )
        tokens = len(chunk_offsets)
        if tokens < 1 or tokens > target:
            raise ValueError("explicit memory chunk exceeds the standalone token budget")
        chunks.append(replace(
            span, token_count=tokens, representation_version=REPRESENTATION_VERSION,
        ))
    return ExplicitEmbeddingPlan(len(offsets), target, chunks)


def embedding_chunk_table_exists(cursor) -> bool:
    cursor.execute("SELECT to_regclass(%s) IS NOT NULL", (CHUNK_TABLE,))
    row = cursor.fetchone()
    return bool(row and row[0] is True)


def require_embedding_chunk_table(conn) -> None:
    with conn.cursor() as cursor:
        if not embedding_chunk_table_exists(cursor):
            raise RuntimeError("MIGRATION_REQUIRED: explicit_memory_embedding_chunks")


def embed_explicit_chunks(chunks, embedder, config) -> tuple[list[float], list[list[float]]]:
    vectors = [embedder(chunk.embed_text, config) for chunk in chunks]
    return aggregate_parent_embedding(vectors), vectors


def store_explicit_chunks(cursor, memory_id, content, model, parent, chunks, vectors) -> bool:
    """Replace the vector projection inside the caller's write transaction."""
    def literal(vector):
        return "[" + ",".join(str(float(value)) for value in vector) + "]"

    cursor.execute(
        "UPDATE public.explicit_memories SET embedding = %s::vector, embed_model = %s "
        "WHERE memory_id = %s AND status = 'active' AND content = %s",
        (literal(parent), model, memory_id, content),
    )
    if cursor.rowcount != 1:
        return False
    cursor.execute(f"DELETE FROM {CHUNK_TABLE} WHERE memory_id = %s", (memory_id,))
    cursor.executemany(
        f"""
        INSERT INTO {CHUNK_TABLE}
            (memory_id, chunk_index, source_start, source_end, source_sha256,
             token_count, representation_version, embed_model, embedding)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
        """,
        [
            (memory_id, chunk.chunk_index, chunk.source_start, chunk.source_end,
             chunk.source_sha256, chunk.token_count, chunk.representation_version,
             model, literal(vector))
            for chunk, vector in zip(chunks, vectors)
        ],
    )
    return True
