"""Admin projections use PG lineage, not a snapshot from another run or store."""
from contextlib import nullcontext

import pytest

from v3core import topic_v2 as v2
from v3core.tools import topic_correct as tc


class AdminCursor:
    def __init__(self):
        self.writes = []
        self.id_conflict = False
        self.duplicate_topic = True
        self.claims = [("old", "t_1", "retired", "fact", "superseded", "new", "replaced", None, None),
                       ("new", "t_1", "current", "fact", "active", "", "", None, None)]
        self.schema = ("topic_claims", "topic_claim_evidence")

    def execute(self, sql, params=()):
        self.one, self.many = None, []
        if "to_regclass('public.topic_claims')" in sql:
            self.one = self.schema
        elif "to_regclass(%s)" in sql:
            self.one = (None,)  # optional topic_entries is not installed
        elif "FROM public.topics WHERE" in sql:
            self.one = ("t_1", "current title", "PG summary", "PG prose", ["db"], "active")
        elif "information_schema.columns" in sql:
            pass
        elif sql.startswith("SELECT 1 FROM public.topic_claims"):
            self.one = (1,) if self.id_conflict else None
        elif "FROM public.topic_claims " in sql:
            if self.claims is None:
                raise RuntimeError("claim read failed")
            self.many = self.claims
        elif "FROM public.topic_claim_evidence " in sql:
            self.many = [("old", 11, "supports"), ("new", 22, "supports")]
        elif sql.startswith("INSERT INTO"):
            self.writes.append((sql, params))
            self.rowcount = 0 if self.duplicate_topic and "ON CONFLICT (topic_id) DO NOTHING" in sql else 1
        else:
            pytest.fail(sql)

    def fetchone(self):
        return self.one

    def fetchall(self):
        return self.many


@pytest.fixture
def cur(monkeypatch):
    cursor = AdminCursor()
    monkeypatch.setattr(v2, "_topic_write_guard", lambda *_: nullcontext())
    monkeypatch.setattr(tc, "_pg_tx_exec", lambda pg, fn: fn(cursor))
    return cursor


def stale_mirror(tmp_path):
    path = tmp_path / "topic_v2_dossiers.json"
    v2.save_dossiers(path, [
        v2.TopicDossier(topic_id="t_1", title="old title", current_claims=[
            v2.TopicClaim(claim_id="old", text="stale text", evidence_qa_ids=[99])]),
        v2.TopicDossier(topic_id="local-only", title="legacy-only dossier"),
    ])
    return path


def add(tmp_path):
    return tc._pg_add_entry({"topic_id": "t_1", "entry": {"question": "manual note"}},
                            pg=object(), state_dir=tmp_path, embed_cfg=None)


@pytest.mark.parametrize("mirror", ["missing", "stale", "corrupt"])
def test_add_entry_preserves_pg_claims_in_any_mirror_state(tmp_path, cur, mirror):
    path = tmp_path / "topic_v2_dossiers.json"
    if mirror == "stale":
        stale_mirror(tmp_path)
    elif mirror == "corrupt":
        path.write_text("{invalid")
    before = path.read_bytes() if path.exists() else None
    assert add(tmp_path)["success"]
    [(sql, projection)] = [(s, p) for s, p in cur.writes if "INTO public.topics " in s]
    assert projection[1] == "current title"
    header = v2.parse_topic_v2_header(projection[3])
    assert header["active_qas"] == [22] and header["superseded_qas"] == [11]
    assert "current" in projection[3] and "manual note" in projection[3] and "stale text" not in projection[3]
    assert any("'superseded'" in s and p[0] == "old" for s, p in cur.writes)
    assert (path.read_bytes() if path.exists() else None) == before


def test_edit_ignores_supplied_and_stale_local_header(tmp_path, cur):
    path = stale_mirror(tmp_path)
    before = path.read_bytes()
    incoming = '<!-- topic_v2:{"v":2,"active_qas":[999]} -->\nnew prose'
    res = tc._pg_edit({"topic_id": "t_1", "field": "body", "new_content": incoming},
                      pg=object(), state_dir=tmp_path, embed_cfg=None)
    assert res["success"]
    (_, projection), = cur.writes
    assert v2.parse_topic_v2_header(projection[3])["active_qas"] == [22]
    assert v2.strip_topic_v2_header(projection[3]) == "new prose"
    assert path.read_bytes() == before


def test_failed_claim_read_does_not_use_available_json(tmp_path, cur):
    path = stale_mirror(tmp_path)
    before = path.read_bytes()
    cur.claims = None
    with pytest.raises(RuntimeError, match="claim read failed"):
        add(tmp_path)
    assert not cur.writes and path.read_bytes() == before


def test_zero_claim_rows_use_matching_legacy_history_without_replacing_file(tmp_path, cur):
    path = stale_mirror(tmp_path)
    before = path.read_bytes()
    cur.claims = []
    assert add(tmp_path)["success"]
    _, projection = cur.writes[0]
    assert projection[1] == "current title"
    assert v2.parse_topic_v2_header(projection[3])["active_qas"] == [99]
    assert "stale text" in projection[3] and "manual note" in projection[3]
    assert path.read_bytes() == before


def test_legacy_schema_keeps_legacy_json_writable(tmp_path, cur):
    path = stale_mirror(tmp_path)
    cur.schema = (None, None)
    assert add(tmp_path)["success"]
    dossiers = {d.topic_id: d for d in v2.load_dossiers(path)}
    assert dossiers["local-only"].title == "legacy-only dossier"
    assert dossiers["t_1"].current_claims[-1].text == "manual note"
    assert all("INTO public.topic_claim" not in s for s, _ in cur.writes)


def test_duplicate_create_cannot_sync_or_replace_existing_claims(tmp_path, cur):
    res = tc._pg_create({"title": "duplicate", "summary": "new value"},
                        pg=object(), state_dir=tmp_path, embed_cfg=None)
    assert not res["success"] and "已存在" in res["error"]
    (sql, _), = cur.writes
    assert "ON CONFLICT (topic_id) DO NOTHING" in sql


def test_recreated_source_cannot_take_claim_back_from_merge_target(tmp_path, cur):
    cur.duplicate_topic = False  # the former source row is gone
    cur.id_conflict = True  # its deterministic claim_id is now owned by the target
    with pytest.raises(RuntimeError, match="already in use"):
        tc._pg_create({"title": "former source", "summary": "same original claim"},
                      pg=object(), state_dir=tmp_path, embed_cfg=None)
    assert all("INTO public.topic_claims " not in s for s, _ in cur.writes)


def test_empty_legacy_placeholder_cannot_discard_the_pg_body(tmp_path, cur):
    path = tmp_path / "topic_v2_dossiers.json"
    v2.save_dossiers(path, [v2.TopicDossier(topic_id="t_1", title="empty placeholder")])
    cur.claims = []
    assert add(tmp_path)["success"]
    _, projection = cur.writes[0]
    assert "PG prose" in projection[3] and "manual note" in projection[3]
