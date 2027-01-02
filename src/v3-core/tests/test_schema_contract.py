"""Schema contract: one description of the schema, shared by every surface.

Why these tests exist
---------------------
On 2026-10-19 a running install wrote ``qa_pairs`` rows that included
``merged_event_ids``; the database had never received the column, so every
flush failed with 42703 — 126 logged attempts, no row — while

  * ``schema_versions`` held a ``v0.2`` row (bookkeeping looked fine),
  * ``hippocampus doctor`` reported the schema OK, and
  * ``reliability.health`` reported the canonical tables present.

Each surface carried its own hand-written list of "the schema" and each list
was incomplete in a different way. These tests pin the invariant that makes the
drift detectable: the shipped DDL is the single source, and every diagnostic is
a superset of what the writer actually needs.

All offline — ``tests/conftest.py`` hard-blocks ``psycopg2.connect``.
"""
from __future__ import annotations

import re
import pytest

from v3core import schema_contract as sc


# ---------------------------------------------------------------------------
# Fakes — a connection that answers only the two probe statements.
# ---------------------------------------------------------------------------
class _Cur:
    def __init__(self, conn):
        self._conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        norm = " ".join((sql or "").split()).lower()
        if "from information_schema.columns" in norm:
            self._rows = list(self._conn.column_rows)
            return
        if "from schema_versions" in norm:
            if self._conn.ledger_error:
                raise RuntimeError(self._conn.ledger_error)
            self._rows = [(v,) for v in self._conn.ledger]
            return
        raise RuntimeError(f"unmodelled SQL: {sql}")

    def fetchall(self):
        return list(getattr(self, "_rows", []))


class FakeConn:
    def __init__(self, columns=None, ledger=(), ledger_error=""):
        self.column_rows = list(columns or [])
        self.ledger = tuple(ledger)
        self.ledger_error = ledger_error
        self.rolled_back = False

    def cursor(self):
        return _Cur(self)

    def rollback(self):
        self.rolled_back = True


def _full_schema(contract=None):
    contract = contract or sc.load_contract()
    return [
        (table, column)
        for table, columns in contract.required_columns().items()
        for column in columns
    ]


# ---------------------------------------------------------------------------
# The contract itself
# ---------------------------------------------------------------------------
def test_contract_is_derived_from_the_shipped_ddl():
    contract = sc.load_contract()
    assert contract.version == sc.CONTRACT_VERSION
    # Every table the DDL declares is required ...
    assert "qa_pairs" in contract.required_tables()
    assert "assistant_deliveries" in contract.required_tables()
    assert "derived_memory_invalidations" in contract.required_tables()
    assert "embedding_failures" in contract.required_tables()
    # ... and the writer's column really is in it. This single assertion is the
    # one that would have failed on 2026-10-18.
    assert "merged_event_ids" in contract.required_columns()["qa_pairs"]


def test_optional_tables_are_never_required():
    contract = sc.load_contract()
    for table in sc.OPTIONAL_TABLES:
        assert table not in contract.required_tables()
    # note_segments is the concrete case: no shipped DDL creates it, and the
    # reader degrades on UndefinedTable — it must not be demanded of installs.
    assert "note_segments" not in contract.required_tables()


def test_every_required_table_is_reachable_on_an_old_install():
    """A table must be either a v0.2 base table or created by the upgrade."""
    contract = sc.load_contract()
    base_tables = set(sc.V0_2_BASE_COLUMNS)
    created = set(contract.upgrade_created_tables)
    unreachable = [
        t for t in contract.required_tables()
        if t not in base_tables and t not in created
    ]
    assert not unreachable, (
        "these tables exist in the DDL but no upgrade path creates them: "
        f"{unreachable}"
    )


def _baseline_columns_for_table(table: str) -> set[str]:
    """Earliest shipped column set for ``table`` (v0.2 base or post-v0.2 initial)."""
    if table in sc.V0_2_BASE_COLUMNS:
        return set(sc.V0_2_BASE_COLUMNS[table])
    if table in sc.UPGRADE_TABLE_INITIAL_COLUMNS:
        return set(sc.UPGRADE_TABLE_INITIAL_COLUMNS[table])
    return set()


def _find_unreachable_columns(
    contract: sc.SchemaContract,
    *,
    v0_2_base: dict[str, tuple[str, ...]] | None = None,
    post_v0_2_base: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, list[str]]:
    base_v0_2 = sc.V0_2_BASE_COLUMNS if v0_2_base is None else v0_2_base
    base_post = (
        sc.UPGRADE_TABLE_INITIAL_COLUMNS if post_v0_2_base is None else post_v0_2_base
    )
    unreachable: dict[str, list[str]] = {}
    for table in contract.required_tables():
        if table in base_v0_2:
            base = set(base_v0_2[table])
        elif table in base_post:
            base = set(base_post[table])
        else:
            unreachable[table] = list(contract.tables[table].columns)
            continue
        altered = set(contract.upgrade_added_columns.get(table, ()))
        gap = [c for c in contract.tables[table].columns if c not in base | altered]
        if gap:
            unreachable[table] = gap
    return unreachable


_SQL_COMMENT_RE = re.compile(r"--[^\n]*")
_SQL_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")
_ALTER_ADD_COL_RE = re.compile(
    r"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?public\.(\w+)\s+"
    r"ADD\s+COLUMN\s+IF\s+NOT\s+EXISTS\s+(\w+)",
    re.I,
)
_CREATE_INDEX_STMT_RE = re.compile(
    r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?(\w+)\s+"
    r"ON\s+public\.(\w+)\s*(.*?);",
    re.S | re.I,
)
_IDENT_TOKEN_RE = re.compile(r"\b[a-z_][a-z0-9_]*\b", re.I)
_INDEX_KEY_NON_COLUMNS = {
    "asc", "desc", "nulls", "first", "last", "collate",
    "vector_cosine_ops", "vector_l2_ops", "vector_ip_ops",
    "gin_trgm_ops", "jsonb_path_ops", "text_pattern_ops",
}
_WHERE_SQL_KEYWORDS = {
    "and", "or", "not", "is", "null", "true", "false", "in", "between",
    "like", "ilike", "similar", "to", "escape", "case", "when", "then",
    "else", "end", "cast", "any", "all", "some", "collate", "exists",
    "distinct", "from",
}


def _extract_index_columns(index_tail: str) -> tuple[list[str], list[str]]:
    """Parse (indexed_columns, predicate_columns) from the tail of CREATE INDEX."""
    tail = index_tail.strip()
    # Optional USING <method>
    m_using = re.match(r"USING\s+\w+\s*", tail, re.I)
    if m_using:
        tail = tail[m_using.end():]
    assert tail.startswith("("), f"unexpected CREATE INDEX syntax: {index_tail!r}"

    # Extract balanced key-column list (...)
    depth = 0
    close_idx = -1
    for i, ch in enumerate(tail):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_idx = i
                break
    assert close_idx != -1, f"unbalanced parentheses in CREATE INDEX: {index_tail!r}"

    key_expr = tail[1:close_idx]
    rest = tail[close_idx + 1:]

    key_cols: list[str] = []
    for part in key_expr.split(","):
        cleaned = _SQL_STRING_LITERAL_RE.sub("", part)
        for tok in _IDENT_TOKEN_RE.findall(cleaned):
            low = tok.lower()
            if low in _INDEX_KEY_NON_COLUMNS:
                continue
            if low not in key_cols:
                key_cols.append(low)

    where_cols: list[str] = []
    m_where = re.search(r"\bWHERE\b(.*)$", rest, re.S | re.I)
    if m_where:
        pred = _SQL_STRING_LITERAL_RE.sub("", m_where.group(1))
        for tok in _IDENT_TOKEN_RE.findall(pred):
            low = tok.lower()
            if low in _WHERE_SQL_KEYWORDS:
                continue
            if low not in where_cols:
                where_cols.append(low)

    return key_cols, where_cols


def _find_index_ordering_violations(
    sql: str,
    *,
    initial_columns: dict[str, set[str]] | None = None,
) -> list[str]:
    """Walk expanded upgrade SQL in statement order and verify CREATE INDEX ordering.

    Every indexed column and partial-index WHERE predicate column must already be
    guaranteed either by the table's earliest shipped snapshot or by an earlier
    ``ALTER TABLE ... ADD COLUMN IF NOT EXISTS`` statement in ``sql``.
    """
    clean = _SQL_COMMENT_RE.sub("", sql)
    if initial_columns is None:
        available: dict[str, set[str]] = {}
        for t, cols in sc.V0_2_BASE_COLUMNS.items():
            available[t] = set(cols)
        for t, cols in sc.UPGRADE_TABLE_INITIAL_COLUMNS.items():
            available[t] = set(cols)
    else:
        available = {t: set(cols) for t, cols in initial_columns.items()}

    events: list[tuple[int, str, re.Match[str]]] = []
    for m in _ALTER_ADD_COL_RE.finditer(clean):
        events.append((m.start(), "alter", m))
    for m in _CREATE_INDEX_STMT_RE.finditer(clean):
        events.append((m.start(), "index", m))
    events.sort(key=lambda item: item[0])

    violations: list[str] = []
    for _, kind, m in events:
        if kind == "alter":
            table, col = m.group(1), m.group(2)
            available.setdefault(table, set()).add(col)
            continue
        idx_name, table, tail = m.group(1), m.group(2), m.group(3)
        key_cols, where_cols = _extract_index_columns(tail)
        known = available.get(table, set())
        missing_keys = [c for c in key_cols if c not in known]
        missing_where = [c for c in where_cols if c not in known]
        if missing_keys or missing_where:
            parts = []
            if missing_keys:
                parts.append(f"indexed columns {missing_keys}")
            if missing_where:
                parts.append(f"WHERE predicate columns {missing_where}")
            violations.append(
                f"{table}.{idx_name}: references unguarded " + " and ".join(parts)
            )
    return violations


def test_every_column_is_reachable_on_an_old_install():
    """Every DDL column is in its earliest shipped snapshot or brought by an upgrade guard.

    This is the anti-drift gate for BOTH v0.2 base tables and all post-v0.2
    upgrade-created tables: adding a column to any table's CREATE TABLE without
    a matching ``ADD COLUMN IF NOT EXISTS`` in upgrade_v0_2.sql (or its included
    sidecars) fails here, instead of shipping a schema existing installs cannot
    reach.
    """
    contract = sc.load_contract()
    unreachable = _find_unreachable_columns(contract)
    assert not unreachable, (
        "these columns exist in the DDL but neither the earliest shipped "
        f"snapshot nor an ADD COLUMN IF NOT EXISTS guard provides them: {unreachable}"
    )


def test_post_v0_2_column_without_guard_fails_reachability_gate():
    """Negative control: an unguarded new column on a post-v0.2 table is caught."""
    contract = sc.load_contract()
    tables = dict(contract.tables)
    orig = tables["derived_memory_invalidations"]
    tables["derived_memory_invalidations"] = sc.TableSpec(
        name=orig.name,
        columns=orig.columns + ("unguarded_future_col",),
    )
    mutated = sc.SchemaContract(
        version=contract.version,
        tables=tables,
        indexes=contract.indexes,
        upgrade_created_tables=contract.upgrade_created_tables,
        upgrade_added_columns=contract.upgrade_added_columns,
        ledger_versions=contract.ledger_versions,
    )
    unreachable = _find_unreachable_columns(mutated)
    assert unreachable == {"derived_memory_invalidations": ["unguarded_future_col"]}


def test_v0_2_baseline_contains_no_phantom_columns():
    contract = sc.load_contract()
    for table, columns in sc.V0_2_BASE_COLUMNS.items():
        ddl = set(contract.tables[table].columns)
        phantom = [c for c in columns if c not in ddl]
        assert not phantom, f"{table}: baseline names columns the DDL lacks: {phantom}"


def test_upgrade_table_initial_columns_cover_all_upgrade_tables_without_phantoms():
    contract = sc.load_contract()
    missing_tables = [
        t for t in contract.upgrade_created_tables
        if t not in sc.UPGRADE_TABLE_INITIAL_COLUMNS
    ]
    assert not missing_tables, (
        f"post-v0.2 tables missing from UPGRADE_TABLE_INITIAL_COLUMNS: {missing_tables}"
    )
    for table, columns in sc.UPGRADE_TABLE_INITIAL_COLUMNS.items():
        assert table in contract.tables, f"{table}: not present in shipped DDL"
        ddl = set(contract.tables[table].columns)
        phantom = [c for c in columns if c not in ddl]
        assert not phantom, f"{table}: initial snapshot names columns the DDL lacks: {phantom}"


def test_every_upgrade_create_index_preceded_by_column_guarantee():
    """Static DDL ordering gate across expanded upgrade_v0_2.sql (+ qa_embedding_chunks.sql)."""
    expanded_upgrade = sc._expand_includes(sc._read_artifact(sc.UPGRADE_ARTIFACT))
    combined = expanded_upgrade + "\n" + sc._read_artifact(sc.QA_CHUNKS_ARTIFACT)
    index_count = len(_CREATE_INDEX_STMT_RE.findall(_SQL_COMMENT_RE.sub("", expanded_upgrade)))
    assert index_count >= 44, f"expected >= 44 CREATE INDEX statements, saw {index_count}"
    violations = _find_index_ordering_violations(combined)
    assert not violations, (
        "CREATE INDEX references columns without an earlier snapshot or "
        f"ADD COLUMN IF NOT EXISTS guard: {violations}"
    )


def test_index_ordering_gate_rejects_index_before_add_column():
    """Negative control: CREATE INDEX before ADD COLUMN IF NOT EXISTS fails the gate."""
    bad_key_sql = """
    CREATE INDEX IF NOT EXISTS derived_memory_invalidations_late_idx
        ON public.derived_memory_invalidations (late_col);
    ALTER TABLE public.derived_memory_invalidations
        ADD COLUMN IF NOT EXISTS late_col TEXT;
    """
    violations = _find_index_ordering_violations(bad_key_sql)
    assert len(violations) == 1
    assert "derived_memory_invalidations.derived_memory_invalidations_late_idx" in violations[0]
    assert "late_col" in violations[0]

    bad_where_sql = """
    CREATE INDEX IF NOT EXISTS session_checkpoints_late_where_idx
        ON public.session_checkpoints (session_id)
        WHERE late_flag IS NOT NULL;
    ALTER TABLE public.session_checkpoints
        ADD COLUMN IF NOT EXISTS late_flag TEXT;
    """
    where_violations = _find_index_ordering_violations(bad_where_sql)
    assert len(where_violations) == 1
    assert "late_flag" in where_violations[0]


def test_upgrade_guards_topics_created_at():
    """public.topics must carry an idempotent ADD COLUMN IF NOT EXISTS created_at guard."""
    upgrade = sc._read_artifact(sc.UPGRADE_ARTIFACT)
    assert re.search(
        r"ALTER\s+TABLE\s+public\.topics\s+ADD\s+COLUMN\s+IF\s+NOT\s+EXISTS\s+created_at\b",
        upgrade,
        re.I,
    ), "upgrade_v0_2.sql must guard public.topics.created_at"


def test_write_requirements_are_part_of_the_contract():
    contract = sc.load_contract()
    required = contract.required_columns()
    for table, columns in sc.WRITE_REQUIRED_COLUMNS.items():
        assert table in required, f"{table} is a write target but not in the contract"
        missing = [c for c in columns if c not in required[table]]
        assert not missing, f"{table}: writer needs columns outside the contract: {missing}"


def test_diagnostics_are_never_weaker_than_the_writer():
    """doctor / upgrade / health must cover at least the write requirement."""
    from v3core import distribution_cli as dc
    from v3core.reliability import health

    contract = sc.load_contract()
    required = contract.required_columns()

    # upgrade dry-run diff
    for table, columns in required.items():
        assert table in dc._UPGRADE_TABLE_REQUIRED_COLUMNS, (
            f"upgrade dry-run does not look at {table}"
        )
        assert set(columns) <= set(dc._UPGRADE_TABLE_REQUIRED_COLUMNS[table])

    # health canonical tables / indexes / ledger revision
    assert set(contract.required_tables()) <= set(health.CANONICAL_TABLES)
    assert set(contract.required_indexes()) == set(health.CANONICAL_INDEXES)
    assert "only" not in contract.indexes
    assert len(contract.required_indexes()) >= 44
    assert len(contract.vector_tables()) >= 10
    assert "explicit_memories" in contract.vector_tables()
    assert "qa_embedding_chunks" in contract.vector_tables()
    assert "observation_embedding_chunks" in contract.vector_tables()
    assert health.EXPECTED_SCHEMA_VERSION == sc.CONTRACT_VERSION

    # the write-critical columns specifically
    for table, columns in sc.WRITE_REQUIRED_COLUMNS.items():
        assert set(columns) <= set(dc._UPGRADE_TABLE_REQUIRED_COLUMNS[table])


# ---------------------------------------------------------------------------
# probe(): the negative controls this incident needed
# ---------------------------------------------------------------------------
def test_probe_ready_when_everything_is_present():
    contract = sc.load_contract()
    conn = FakeConn(_full_schema(contract), ledger=contract.ledger_versions)
    status = sc.probe(conn, contract=contract)
    assert status.ready
    assert not status.write_blocked
    assert status.missing_tables == ()
    assert status.missing_columns == {}
    assert status.missing_ledger_versions == ()
    assert "satisfied" in status.summary()


def test_probe_only_merged_event_ids_missing_blocks_writes():
    """The production shape: every table and column except one write column."""
    contract = sc.load_contract()
    columns = [
        (t, c) for t, c in _full_schema(contract)
        if not (t == "qa_pairs" and c == "merged_event_ids")
    ]
    conn = FakeConn(columns, ledger=contract.ledger_versions)
    status = sc.probe(conn, contract=contract)

    assert not status.ready
    assert status.write_blocked
    assert status.missing_columns == {"qa_pairs": ("merged_event_ids",)}
    assert not status.missing_tables
    # The message an operator sees names the exact column.
    assert "qa_pairs.merged_event_ids" in status.summary()
    assert status.as_dict()["missing_columns"]["qa_pairs"] == ["merged_event_ids"]


def test_probe_stale_ledger_with_complete_structure_is_not_migrated():
    """A v0.2 row alone is bookkeeping, not proof of a current schema."""
    contract = sc.load_contract()
    conn = FakeConn(_full_schema(contract), ledger=("v0.2",))
    status = sc.probe(conn, contract=contract)

    assert status.ready  # structure is genuinely complete
    assert status.ledger_behind
    assert status.missing_ledger_versions == ("v0.3", "v0.4", "v0.5")
    assert not status.write_blocked


def test_probe_missing_qa_pairs_table_blocks_writes():
    contract = sc.load_contract()
    columns = [(t, c) for t, c in _full_schema(contract) if t != "qa_pairs"]
    conn = FakeConn(columns, ledger=contract.ledger_versions)
    status = sc.probe(conn, contract=contract)
    assert status.write_blocked
    assert "qa_pairs" in status.missing_tables


def test_probe_missing_ledger_table_is_reported_not_fatal():
    contract = sc.load_contract()
    conn = FakeConn(_full_schema(contract), ledger_error="UndefinedTable")
    status = sc.probe(conn, contract=contract)
    assert status.ready  # structure is what decides readiness
    assert not status.ledger_table_present
    assert status.missing_ledger_versions == contract.ledger_versions


def test_probe_failure_never_blocks_writes():
    """A broken diagnostic must not become a memory outage."""
    contract = sc.load_contract()

    class Exploding(FakeConn):
        def cursor(self):
            raise RuntimeError("connection lost")

    status = sc.probe(Exploding(), contract=contract)
    assert not status.ready
    assert not status.write_blocked
    assert "connection lost" in status.probe_error


def test_no_sql_keyword_is_parsed_as_a_column():
    """A multi-line CHECK clause must not contribute columns.

    ``explicit_memories`` ends with a CHECK whose continuation line starts with
    ``AND``; recording that as a column makes every install look permanently
    un-migrated.
    """
    contract = sc.load_contract()
    keywords = {"AND", "OR", "NOT", "CHECK", "CONSTRAINT", "PRIMARY", "UNIQUE",
                "FOREIGN", "REFERENCES", "DEFAULT"}
    offenders = [
        (table, column)
        for table, spec in contract.tables.items()
        for column in spec.columns
        if column.upper() in keywords
    ]
    assert not offenders, offenders
    assert "embed_model" in contract.required_columns()["explicit_memories"]


def test_contract_manifest_matches_the_contract():
    manifest = sc.contract_manifest()
    contract = sc.load_contract()
    assert manifest["contract_version"] == contract.version
    assert manifest["digest"] == contract.digest()
    assert set(manifest["required_tables"]) == set(contract.required_tables())
