"""I01 — pi session parser (real v1.0.0 fixture, SDK-generated).

Contract under test:

  * host="pi"; session_id = header.id; event_id = entry.id (8-hex native).
  * Only role in {user, assistant} message entries.
  * custom_message entries (customType hippocampus-memory) excluded.
  * plain `custom` entries (non-message) skipped.
  * timestamps preserved (entry ISO + message ms).
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

FIX = Path(__file__).resolve().parent / "fixtures" / "i01" / "pi"
SESSION = FIX / (
    "--C--work--migration-project--"
    "/2026-10-02T17-31-41-982Z_01a0fdab-fc1d-74a7-80f2-31beea48a420.jsonl"
)


def _importer():
    mod = importlib.import_module("v3core.importers.pi_sessions")
    return mod.PiSessionImporter()


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    return path


def _header(sid: str = "sess-1") -> dict:
    return {
        "type": "session",
        "version": 3,
        "id": sid,
        "timestamp": "2026-10-02T17:31:41.000Z",
        "cwd": "/tmp/work",
    }


def _user_entry(eid: str | None, parent_id: str | None, text: str, ts: str = "2026-10-02T17:31:41.000Z") -> dict:
    entry: dict = {
        "type": "message",
        "timestamp": ts,
        "message": {"role": "user", "content": text},
    }
    if eid is not None:
        entry["id"] = eid
    if parent_id is not None or eid is not None:
        entry["parentId"] = parent_id
    return entry


def _asst_entry(
    eid: str | None,
    parent_id: str | None,
    text: str | None,
    *,
    ts: str = "2026-10-02T17:31:41.000Z",
    stop_reason: str | None = "stop",
    error_message: str | None = None,
) -> dict:
    msg: dict = {
        "role": "assistant",
        "content": [{"type": "text", "text": text}] if text else [],
    }
    if stop_reason is not None:
        msg["stopReason"] = stop_reason
    if error_message is not None:
        msg["errorMessage"] = error_message
    entry: dict = {
        "type": "message",
        "timestamp": ts,
        "message": msg,
    }
    if eid is not None:
        entry["id"] = eid
    if parent_id is not None or eid is not None:
        entry["parentId"] = parent_id
    return entry


def test_parse_real_session():
    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(SESSION))
    assert len(items) == 6  # 3 user + 3 assistant
    roles = [it.role for it in items]
    assert roles.count("user") == 3
    assert roles.count("assistant") == 3
    assert all(it.host == "pi" for it in items)


def test_native_identity_preserved():
    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(SESSION))
    first_user = items[0]
    assert first_user.role == "user"
    assert first_user.event_id == "9921d832"  # native entry id, verbatim
    assert first_user.identity_kind == "native"
    assert (
        first_user.source_ref == "01a0fdab-fc1d-74a7-80f2-31beea48a420"
    )  # header.id
    assert "存储迁移" in first_user.text  # first user message in the fixture


def test_hippocampus_custom_message_excluded():
    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(SESSION))
    assert not any("hippocampus" in (it.text or "").lower() for it in items)
    assert not any("[长期记忆]" in (it.text or "") for it in items)
    assert imp.excluded_counts.get("skipped_injected", 0) == 1


def test_non_message_entries_skipped():
    imp = _importer()
    imp.reset_excluded_counts()
    list(imp.parse(SESSION))
    # the i01-fixture-marker custom entry
    assert imp.excluded_counts.get("skipped_entries", 0) == 1


def test_assistant_content_blocks_to_text():
    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(SESSION))
    answers = [it.text for it in items if it.role == "assistant"]
    assert any("盘位核对表-2026.xlsx" in a for a in answers)
    assert any("冻结在这一版" in a for a in answers)


def test_discover_finds_cwd_encoded_layout():
    imp = _importer()
    found = imp.discover(FIX)
    assert len(found) == 1
    assert found[0].name.endswith(".jsonl")


def test_real_fixture_effective_parent_chain_and_stop_reason():
    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(SESSION))
    expected_ids = ["9921d832", "72673fd2", "1d3277fb", "ec05a52d", "7a2a0378", "91fc208a"]
    assert [it.event_id for it in items] == expected_ids
    assert [it.provenance["effective_parent_id"] for it in items] == [
        None,
        "9921d832",
        "72673fd2",
        "1d3277fb",
        "ec05a52d",
        "7a2a0378",
    ]
    for it in items:
        if it.role == "assistant":
            assert it.provenance.get("stop_reason") == "stop"
        else:
            assert "stop_reason" not in it.provenance


def test_branched_tree_keeps_active_branch_across_non_message_nodes(tmp_path: Path):
    same_ts = "2026-10-02T18:00:00.000Z"
    session_file = _write_jsonl(
        tmp_path / "branched.jsonl",
        [
            _header("sess-branch"),
            _user_entry("u1", None, "shared question", ts=same_ts),
            {
                "type": "custom",
                "customType": "marker",
                "id": "m1",
                "parentId": "u1",
                "timestamp": same_ts,
            },
            _asst_entry("a1", "m1", "shared answer", ts=same_ts),
            # Abandoned branch off a1
            _user_entry("u2_old", "a1", "old direction", ts=same_ts),
            _asst_entry("a2_old", "u2_old", "old reply", ts=same_ts),
            # Active branch off a1 with an interleaved compaction entry
            {
                "type": "compaction",
                "id": "c1",
                "parentId": "a1",
                "timestamp": same_ts,
                "summary": "compacted",
            },
            _user_entry("u2_new", "c1", "new direction", ts=same_ts),
            _asst_entry("a2_new", "u2_new", "new reply", ts=same_ts),
        ],
    )
    raw_before = session_file.read_bytes()

    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(session_file))

    assert [it.event_id for it in items] == ["u1", "a1", "u2_new", "a2_new"]
    assert [it.provenance["effective_parent_id"] for it in items] == [
        None,
        "u1",
        "a1",
        "u2_new",
    ]
    assert imp.excluded_counts.get("skipped_abandoned_branch", 0) == 2
    assert imp.excluded_counts.get("skipped_entries", 0) == 2
    assert session_file.read_bytes() == raw_before


def test_excludes_aborted_and_errored_assistant_replies(tmp_path: Path):
    session_file = _write_jsonl(
        tmp_path / "aborted.jsonl",
        [
            _header("sess-abort"),
            _user_entry("u1", None, "first question", ts="2026-10-02T18:00:01Z"),
            _asst_entry(
                "a1_aborted",
                "u1",
                "partial reply before cancel",
                ts="2026-10-02T18:00:02Z",
                stop_reason="aborted",
            ),
            _asst_entry(
                "a1_error_empty",
                "a1_aborted",
                None,
                ts="2026-10-02T18:00:03Z",
                stop_reason="error",
            ),
            _asst_entry(
                "a1_errmsg",
                "a1_error_empty",
                "some text with error",
                ts="2026-10-02T18:00:04Z",
                stop_reason="stop",
                error_message="429 rate limit exceeded",
            ),
            _asst_entry(
                "a1_ok",
                "a1_errmsg",
                "final valid answer",
                ts="2026-10-02T18:00:05Z",
                stop_reason="stop",
            ),
            _user_entry("u2", "a1_ok", "second question", ts="2026-10-02T18:00:06Z"),
            _asst_entry(
                "a2_len",
                "u2",
                "longer answer",
                ts="2026-10-02T18:00:07Z",
                stop_reason="length",
            ),
        ],
    )

    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(session_file))

    assert [it.event_id for it in items] == ["u1", "a1_ok", "u2", "a2_len"]
    assert [it.provenance["effective_parent_id"] for it in items] == [
        None,
        "u1",
        "a1_ok",
        "u2",
    ]
    assert items[1].provenance["stop_reason"] == "stop"
    assert items[3].provenance["stop_reason"] == "length"
    assert imp.excluded_counts.get("skipped_aborted", 0) == 3
    assert imp.excluded_counts.get("skipped_empty", 0) == 0


def test_parent_id_cycle_falls_back_to_file_order(tmp_path: Path):
    session_file = _write_jsonl(
        tmp_path / "cycle.jsonl",
        [
            _header("sess-cycle"),
            _user_entry("u1", "a1", "q1", ts="2026-10-02T18:00:01Z"),
            _asst_entry("a1", "u1", "a1", ts="2026-10-02T18:00:02Z"),
        ],
    )

    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(session_file))

    assert [it.event_id for it in items] == ["u1", "a1"]
    assert imp.excluded_counts.get("skipped_abandoned_branch", 0) == 0


def test_dangling_parent_id_falls_back_to_file_order(tmp_path: Path):
    session_file = _write_jsonl(
        tmp_path / "dangling.jsonl",
        [
            _header("sess-dangling"),
            _user_entry("u1", None, "q1", ts="2026-10-02T18:00:01Z"),
            _asst_entry("a1", "missing-parent", "a1", ts="2026-10-02T18:00:02Z"),
        ],
    )

    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(session_file))

    assert [it.event_id for it in items] == ["u1", "a1"]
    assert imp.excluded_counts.get("skipped_abandoned_branch", 0) == 0


def test_legacy_entries_without_id_fall_back_to_file_order(tmp_path: Path):
    session_file = _write_jsonl(
        tmp_path / "legacy.jsonl",
        [
            _header("sess-legacy"),
            _user_entry(None, None, "legacy q1", ts="2026-10-02T18:00:01Z"),
            _asst_entry(None, None, "legacy a1", ts="2026-10-02T18:00:02Z"),
        ],
    )

    imp = _importer()
    imp.reset_excluded_counts()
    items = list(imp.parse(session_file))

    assert [it.text for it in items] == ["legacy q1", "legacy a1"]
    assert all(it.identity_kind == "import-derived" for it in items)
    assert imp.excluded_counts.get("skipped_abandoned_branch", 0) == 0
