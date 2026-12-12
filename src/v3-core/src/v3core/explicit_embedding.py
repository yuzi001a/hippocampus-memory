"""Token-aware vector projection for a single explicit memory."""
from __future__ import annotations

import hashlib
import re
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

# Keep identifiers whole, including hyphenated names. Han characters have
# no reliable whitespace boundaries. Punctuation breaks a phrase.
_UNIT = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|[\u3400-\u9fff]|[^\s]")


def passage_phrases(query: str) -> set[str]:
    """Build bounded literal evidence from the original, unexpanded query."""
    units = _UNIT.findall(query)
    phrases = set()
    for start in range(len(units)):
        words = []
        size = 0
        for word in units[start:start + 8]:
            if not word[0].isalnum():
                break
            words.append(word)
            size += len(word)
            if size < 6:
                continue
            # A bare word, repeated word or short conversational pair is weak.
            # Accept a compound identifier, paired acronyms, or a longer phrase.
            identifier = len(words) == 1 and ("-" in word or "_" in word)
            acronyms = len(words) == 2 and all(w.isupper() and len(w) >= 3 for w in words)
            phrase = len(words) >= 3 and (size >= 12 or any(not w.isascii() for w in words))
            if identifier or ((acronyms or phrase) and len({w.casefold() for w in words}) >= 2):
                phrases.add(" " + " ".join(words).casefold() + " ")
                break
        if len(phrases) >= 64:
            break
    return phrases


def choose_explicit_passage(content: str, chunks, phrases: set[str], *, deadline=None):
    """Return the unique best literal match, keeping the vector winner on ties.

    Each chunk is (index, start, end, source hash, cosine), in vector order.
    Only offsets from this parent can supply the selected text.
    """
    winner = chunks[0]
    if not phrases or len(chunks) < 2:
        return winner
    best = winner
    best_count = 0
    for chunk in chunks:
        if deadline is not None:
            deadline.check(context="explicit passage selection")
        _, start, end, digest, _ = chunk
        if not 0 <= start < end <= len(content):
            continue
        text = content[start:end]
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != digest:
            continue
        normalized = " " + " ".join(_UNIT.findall(text)).casefold() + " "
        count = sum(phrase in normalized for phrase in phrases)
        if count > best_count:
            best, best_count = chunk, count
        elif count == best_count:
            best = winner
    return best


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
