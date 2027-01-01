"""Runtime-integrity core tests.

Covers: content identity (directory vs wheel, same-version-different-code),
copy enumeration + classification, same-environment resolution, shadow /
duplicate / editable detection, and the EXACT 2026-09-19 incident fixture
(shadowed venv runtime) including the post-upgrade PASS case.

The live-process probes run as real subprocesses against fabricated fake
site-packages rooted in tmp_path; no global environment is touched.
"""
from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

from v3core.runtime_integrity import (
    SCOPE_CRITICAL,
    SCOPE_FULL,
    approved_from_wheel,
    build_report,
    fingerprint_directory,
    fingerprint_wheel,
)
from v3core.runtime_integrity.models import (
    ProcessInfo,
    VERDICT_EDITABLE,
    VERDICT_HEALTHY,
    VERDICT_PROCESS_UNVERIFIED,
    VERDICT_SHADOWED,
)

# ── helpers ───────────────────────────────────────────────────────────────


def _write_package(root: Path, marker: str) -> Path:
    """Create a fake v3core package directly under ``root``.

    NOTE: ``newline="\\n"`` is explicit — Windows text mode would otherwise
    translate \\n to \\r\\n and break byte-identity with the wheel contents.
    Real installers (pip/uv) do not translate newlines; the fixture must not
    either or the fingerprints legitimately differ.
    """
    pkg = root / "v3core"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        "# fake v3core\nMARKER = %r\n" % marker, encoding="utf-8", newline="\n"
    )
    (pkg / "embed_chunks.py").write_text(
        "# chunk helper\n", encoding="utf-8", newline="\n"
    )
    (pkg / "embedding.py").write_text(
        "# embedding\n", encoding="utf-8", newline="\n"
    )
    di = root / "v3_core-4.0.0.dist-info"
    di.mkdir(parents=True, exist_ok=True)
    (di / "METADATA").write_text(
        "Name: v3-core\nVersion: 4.0.0\n", encoding="utf-8", newline="\n"
    )
    return pkg


def _make_wheel(dst: Path, marker: str) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w") as z:
        z.writestr("v3core/__init__.py", "# fake v3core\nMARKER = %r\n" % marker)
        z.writestr("v3core/embed_chunks.py", "# chunk helper\n")
        z.writestr("v3core/embedding.py", "# embedding\n")
        z.writestr("v3_core-4.0.0.dist-info/METADATA", "Name: v3-core\nVersion: 4.0.0\n")
    return dst


def _fake_process(pythonpath: str, *, role: str = "serve", pid: int = 4001) -> ProcessInfo:
    return ProcessInfo(
        role=role,
        pid=pid,
        ppid=1,
        name="python.exe",
        executable=sys.executable,
        cmdline="python -m hermes_cli.main serve",
        cwd=None,
        pythonpath=pythonpath,
        virtual_env="",
        path_present=True,
        path_entry_count=5,
        started_at="2099-01-01 00:00:00",
    )


# ── content identity ──────────────────────────────────────────────────────


def test_fingerprint_directory_matches_wheel(tmp_path):
    wheel = _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "AAA")
    site = tmp_path / "sp1"
    _write_package(site, "AAA")
    fp_dir, n_dir = fingerprint_directory(site / "v3core", "v3core", scope=SCOPE_CRITICAL)
    fp_whl, n_whl = fingerprint_wheel(wheel, "v3core", scope=SCOPE_CRITICAL)
    assert fp_dir == fp_whl
    assert n_dir == n_whl and n_dir > 0


def test_fingerprint_full_scope_also_matches(tmp_path):
    wheel = _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "AAA")
    site = tmp_path / "sp1"
    _write_package(site, "AAA")
    fp_dir, n_dir = fingerprint_directory(site / "v3core", "v3core", scope=SCOPE_FULL)
    fp_whl, n_whl = fingerprint_wheel(wheel, "v3core", scope=SCOPE_FULL)
    assert fp_dir == fp_whl
    assert n_dir == n_whl


def test_same_version_different_code_identified(tmp_path):
    """Two builds both claim 4.0.0 in metadata but differ in content:
    the fingerprint must distinguish them (version numbers cannot)."""
    a = tmp_path / "a"
    _write_package(a, "OLD-BUILD")
    b = tmp_path / "b"
    _write_package(b, "NEW-BUILD")
    fa, _ = fingerprint_directory(a / "v3core", "v3core", scope=SCOPE_CRITICAL)
    fb, _ = fingerprint_directory(b / "v3core", "v3core", scope=SCOPE_CRITICAL)
    assert fa is not None and fb is not None
    assert fa != fb


def test_approved_from_wheel_records_identity(tmp_path):
    wheel = _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "AAA")
    appr = approved_from_wheel(wheel, tag="vX")
    assert appr.wheel_sha256 and len(appr.wheel_sha256) == 64
    assert appr.content_fingerprint
    assert appr.tag == "vX"


# ── §23 exact incident fixture: shadowed venv runtime ────────────────────


def test_exact_incident_shadowed_venv_runtime(tmp_path):
    """Recreation of the 2026-09-19 production incident:

    venv holds a LEGACY build, .hermes-runtime holds the APPROVED build,
    and the live process's PYTHONPATH lists venv first — so the process
    loads legacy content while the approved copy is shadowed.
    Expected: SHADOWED_APPROVED_INSTALL (error), explicit who-shadows-whom.
    """
    venv_sp = tmp_path / "venv_sp"
    _write_package(venv_sp, "LEGACY-VENV-BUILD")
    rt_sp = tmp_path / "runtime_sp"
    _write_package(rt_sp, "APPROVED-BUILD")
    approved = approved_from_wheel(
        _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "APPROVED-BUILD"),
        tag="v0.2.1",
    )
    proc = _fake_process(pythonpath=f"{venv_sp}{os.pathsep}{rt_sp}")
    report = build_report(
        extra_roots=[venv_sp, rt_sp],
        approved=approved,
        processes=[proc],
    )
    assert report.verdict == VERDICT_SHADOWED
    assert report.severity == "error"
    pr = report.live_processes[0]
    assert pr.verdict == VERDICT_SHADOWED
    joined = " ".join(pr.notes)
    assert "shadow" in joined.lower()
    # the approved copy must be reported as shadowed, the venv one as active
    by_root = {c.package_root: c for c in report.copies if c.package == "v3core"}
    venv_copy = next(c for r, c in by_root.items() if "venv_sp" in r)
    rt_copy = next(c for r, c in by_root.items() if "runtime_sp" in r)
    assert venv_copy.state == "active"
    assert rt_copy.state == "shadowed"


def test_incident_resolved_after_upgrade(tmp_path):
    """After upgrading the venv copy to the approved content, the exact
    same fixture must PASS."""
    venv_sp = tmp_path / "venv_sp"
    _write_package(venv_sp, "LEGACY-VENV-BUILD")
    rt_sp = tmp_path / "runtime_sp"
    _write_package(rt_sp, "APPROVED-BUILD")
    approved = approved_from_wheel(
        _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "APPROVED-BUILD"),
        tag="v0.2.1",
    )
    # first: shadowed
    proc = _fake_process(pythonpath=f"{venv_sp}{os.pathsep}{rt_sp}")
    r1 = build_report(extra_roots=[venv_sp, rt_sp], approved=approved, processes=[proc])
    assert r1.verdict == VERDICT_SHADOWED

    # upgrade: venv copy replaced with approved content
    _write_package(venv_sp, "APPROVED-BUILD")
    r2 = build_report(extra_roots=[venv_sp, rt_sp], approved=approved, processes=[proc])
    assert r2.verdict == VERDICT_HEALTHY
    assert r2.severity == "info"
    pr = r2.live_processes[0]
    assert pr.verdict == VERDICT_HEALTHY


def test_duplicate_approved_is_info_not_error(tmp_path):
    """Two copies, BOTH matching approved content: benign duplicate."""
    a = tmp_path / "sp_a"
    _write_package(a, "APPROVED-BUILD")
    b = tmp_path / "sp_b"
    _write_package(b, "APPROVED-BUILD")
    approved = approved_from_wheel(
        _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "APPROVED-BUILD"),
        tag="v0.2.1",
    )
    proc = _fake_process(pythonpath=f"{a}{os.pathsep}{b}")
    report = build_report(extra_roots=[a, b], approved=approved, processes=[proc])
    assert report.verdict == VERDICT_HEALTHY
    assert report.severity == "info"
    states = sorted(c.state for c in report.copies if c.package == "v3core")
    assert "active" in states and "duplicate" in states


# ── editable / source tree ────────────────────────────────────────────────


def test_editable_source_tree_is_error(tmp_path):
    src = tmp_path / "repo" / "src" / "v3-core" / "src"
    _write_package(src, "DEV")
    (tmp_path / "repo" / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (tmp_path / "repo" / "src").mkdir(exist_ok=True)
    proc = _fake_process(pythonpath=str(src))
    report = build_report(extra_roots=[src], processes=[proc])
    pr = report.live_processes[0]
    assert pr.verdict == VERDICT_EDITABLE
    assert pr.severity == "error"


# ── no-approved / degraded modes ─────────────────────────────────────────


def test_no_approved_yields_unverified_not_error(tmp_path):
    sp = tmp_path / "sp"
    _write_package(sp, "X")
    report = build_report(extra_roots=[sp], processes=[_fake_process(pythonpath=str(sp))])
    assert report.verdict == VERDICT_PROCESS_UNVERIFIED
    assert report.severity == "warn"


def test_malformed_pythonpath_does_not_crash(tmp_path):
    sp = tmp_path / "sp"
    _write_package(sp, "X")
    sep = os.pathsep
    missing = tmp_path / "definitely-not-here"
    pp = f"{sep}{sep}{sp}{sep}{sep}{missing}{sep}{sep}"
    report = build_report(extra_roots=[sp], processes=[_fake_process(pythonpath=pp)])
    assert report.live_processes
    res = report.live_processes[0].resolution
    assert res is not None
    # the resolution still finds the fake package via the surviving segment
    assert res.v3core_file and "sp" in res.v3core_file.replace("\\", "/")


def test_process_without_python_is_unverified(tmp_path):
    proc = _fake_process(pythonpath="x")
    proc.executable = None
    report = build_report(extra_roots=[], processes=[proc])
    pr = report.live_processes[0]
    assert pr.verdict == VERDICT_PROCESS_UNVERIFIED


# ── resolution faithfulness ──────────────────────────────────────────────


def test_resolution_uses_exact_pythonpath(tmp_path):
    """The probe must resolve under the SUPPLIED pythonpath — the venv-first
    ordering is what makes the incident reproducible at all."""
    sp1 = tmp_path / "one"
    _write_package(sp1, "ONE")
    sp2 = tmp_path / "two"
    _write_package(sp2, "TWO")
    from v3core.runtime_integrity import probe_environment

    res = probe_environment(sys.executable, pythonpath=f"{sp1}{os.pathsep}{sp2}")
    assert res.v3core_file and "one" in res.v3core_file.replace("\\", "/")
    res2 = probe_environment(sys.executable, pythonpath=f"{sp2}{os.pathsep}{sp1}")
    assert res2.v3core_file and "two" in res2.v3core_file.replace("\\", "/")


def test_delegated_non_python_launcher_verifies_child_worker(tmp_path):
    """Non-Python parent launcher delegates to its v3core-bearing child worker."""
    sp = tmp_path / "gen_sp"
    _write_package(sp, "APPROVED-BUILD")
    approved = approved_from_wheel(
        _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "APPROVED-BUILD"),
        tag="v4.24.1",
    )
    launcher = ProcessInfo(
        role="gateway",
        pid=4100,
        ppid=1,
        name="hermes.exe",
        executable=None,
        cmdline="hermes gateway run",
        cwd=None,
        pythonpath="",
        virtual_env="",
        path_present=True,
        path_entry_count=1,
        started_at="2099-01-01 00:00:00",
    )
    child = _fake_process(pythonpath=str(sp), role="gateway", pid=4101)
    child.ppid = 4100
    report = build_report(extra_roots=[sp], approved=approved, processes=[launcher, child])
    assert report.verdict == VERDICT_HEALTHY
    assert report.severity == "info"
    assert len(report.live_processes) == 1
    assert report.live_processes[0].process.pid == 4101
    assert "delegated_from_launcher_pid=4100" in report.live_processes[0].notes
    assert report.details["delegated_launchers"] == [
        {
            "role": "gateway",
            "pid": 4100,
            "name": "hermes.exe",
            "executable": None,
            "delegated_to_pids": [4101],
        }
    ]


def test_delegated_python_launcher_without_v3core_verifies_child_and_flags_bad_child(tmp_path, monkeypatch):
    """Python launcher without v3core delegates to child, and never masks a bad child."""
    from v3core.runtime_integrity import contract
    from v3core.runtime_integrity.models import ResolutionResult

    real_probe = contract.probe_environment
    sp_approved = tmp_path / "gen_sp"
    _write_package(sp_approved, "APPROVED-BUILD")
    sp_legacy = tmp_path / "legacy_sp"
    _write_package(sp_legacy, "LEGACY-BUILD")
    approved = approved_from_wheel(
        _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "APPROVED-BUILD"),
        tag="v4.24.1",
    )

    launcher = _fake_process(pythonpath="", role="gateway", pid=4200)
    launcher.ppid = 1
    child_ok = _fake_process(pythonpath=str(sp_approved), role="gateway", pid=4201)
    child_ok.ppid = 4200

    def _fake_probe(py, *, pythonpath, cwd=None, timeout=120.0):
        if pythonpath == "":
            return ResolutionResult(
                python_executable=py,
                pythonpath=pythonpath,
                cwd=cwd,
                error="ModuleNotFoundError: No module named 'v3core'",
            )
        return real_probe(py, pythonpath=pythonpath, cwd=cwd, timeout=timeout)

    monkeypatch.setattr(contract, "probe_environment", _fake_probe)

    r_ok = build_report(extra_roots=[sp_approved], approved=approved, processes=[launcher, child_ok])
    assert r_ok.verdict == VERDICT_HEALTHY
    assert len(r_ok.live_processes) == 1
    assert r_ok.live_processes[0].process.pid == 4201
    assert r_ok.details["delegated_launchers"][0]["delegated_to_pids"] == [4201]

    child_bad = _fake_process(pythonpath=f"{sp_legacy}{os.pathsep}{sp_approved}", role="gateway", pid=4202)
    child_bad.ppid = 4200
    r_bad = build_report(
        extra_roots=[sp_legacy, sp_approved],
        approved=approved,
        processes=[launcher, child_bad],
    )
    assert r_bad.verdict == VERDICT_SHADOWED
    assert r_bad.severity == "error"
    assert len(r_bad.live_processes) == 1
    assert r_bad.live_processes[0].process.pid == 4202


def test_launcher_without_verified_child_stays_unverified():
    """Fail-closed: a launcher with no v3core-resolving child remains unverified."""
    launcher = ProcessInfo(
        role="gateway",
        pid=4300,
        ppid=1,
        name="hermes.exe",
        executable=None,
        cmdline="hermes gateway run",
        cwd=None,
        pythonpath="",
        virtual_env="",
        path_present=True,
        path_entry_count=1,
        started_at="2099-01-01 00:00:00",
    )
    report = build_report(extra_roots=[], processes=[launcher])
    assert report.verdict == VERDICT_PROCESS_UNVERIFIED
    assert len(report.live_processes) == 1
    assert report.details["delegated_launchers"] == []


def test_live_discovery_follows_child_across_intermediate_shim(tmp_path, monkeypatch):
    """Live discovery resolves child across intermediate shim (4400 -> 4401 -> 4402)."""
    from v3core.runtime_integrity import contract

    sp = tmp_path / "gen_sp"
    _write_package(sp, "APPROVED-BUILD")
    approved = approved_from_wheel(
        _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "APPROVED-BUILD"),
        tag="v4.24.1",
    )
    launcher = ProcessInfo(
        role="gateway",
        pid=4400,
        ppid=1,
        name="hermes.exe",
        executable=None,
        cmdline="hermes gateway run",
        cwd=None,
        pythonpath="",
        virtual_env="",
        path_present=True,
        path_entry_count=1,
        started_at="2099-01-01 00:00:00",
    )
    grandchild = _fake_process(pythonpath=str(sp), role="gateway", pid=4402)
    grandchild.ppid = 4401

    monkeypatch.setattr(contract, "discover_processes", lambda extra_pids=None: ([launcher], []))
    monkeypatch.setattr(
        contract,
        "_discover_child_python_processes",
        lambda parent_pid, *, role, exclude_pids, degraded: [grandchild] if parent_pid == 4400 else [],
    )
    report = build_report(extra_roots=[sp], approved=approved)
    assert report.verdict == VERDICT_HEALTHY
    assert report.severity == "info"
    assert [pr.process.pid for pr in report.live_processes] == [4402]
    assert report.details["delegated_launchers"][0]["delegated_to_pids"] == [4402]


def test_role_for_cmdline_and_probe_filter_allow_isolated_runpy_gateway():
    from v3core.runtime_integrity import contract

    gw_cmd = 'python -I -c "import runpy; sys.argv=[\'hermes\', \'gateway\', \'run\']"'
    srv_cmd = 'python -I -c "import runpy; sys.argv=[\'hermes\', \'serve\']"'
    assert contract._role_for_cmdline(gw_cmd) == "gateway"
    assert contract._role_for_cmdline(srv_cmd) == "serve"
    assert contract._is_doctor_or_probe_cmdline(gw_cmd) is False
    assert contract._is_doctor_or_probe_cmdline("python -m v3core.cli doctor --runtime") is True
    assert contract._is_doctor_or_probe_cmdline("python -c \"print('__PROBE_JSON__')\"") is True


def _make_fake_psutil_tree(nodes: dict[int, dict]):
    class _FakeProc:
        def __init__(self, pid: int):
            self.pid = pid
            self._d = nodes[pid]
            self.info = {
                "pid": pid,
                "ppid": self._d.get("ppid", 1),
                "name": self._d.get("name", ""),
                "cmdline": list(self._d.get("cmdline", [])),
                "create_time": 1_700_000_000.0,
                "exe": self._d.get("exe"),
            }

        def name(self):
            return self._d.get("name", "")

        def exe(self):
            return self._d.get("exe")

        def cmdline(self):
            return list(self._d.get("cmdline", []))

        def environ(self):
            return dict(self._d.get("env", {}))

        def cwd(self):
            return self._d.get("cwd")

        def children(self, recursive=False):
            assert recursive is False
            return [_FakeProc(cpid) for cpid in self._d.get("children", [])]

    class _FakePsutil:
        @staticmethod
        def Process(pid: int):
            return _FakeProc(pid)

    return _FakePsutil()


def test_discover_child_python_processes_keeps_runpy_worker_and_ignores_tool_subprocesses(monkeypatch):
    from v3core.runtime_integrity import contract

    tree = {
        7684: {"name": "python.exe", "exe": sys.executable, "children": [3924, 9002]},
        3924: {
            "ppid": 7684,
            "name": "python.exe",
            "exe": sys.executable,
            "cmdline": ["python", "-I", "-c", "import runpy; sys.argv=['hermes', 'gateway', 'run']"],
            "children": [13064, 9001],
        },
        13064: {
            "ppid": 3924,
            "name": "python.exe",
            "exe": sys.executable,
            "cmdline": ["python", "-c", "print('tool')"],
            "children": [],
        },
        9001: {"ppid": 3924, "name": "cmd.exe", "exe": "cmd.exe", "cmdline": ["cmd", "/c", "python"], "children": [17292]},
        17292: {"ppid": 9001, "name": "python.exe", "exe": sys.executable, "cmdline": ["python", "script.py"], "children": []},
        9002: {"ppid": 7684, "name": "powershell.exe", "exe": "powershell.exe", "cmdline": ["powershell"], "children": [17293]},
        17293: {"ppid": 9002, "name": "python.exe", "exe": sys.executable, "cmdline": ["python", "other.py"], "children": []},
    }
    monkeypatch.setattr(contract, "psutil", _make_fake_psutil_tree(tree))
    found = contract._discover_child_python_processes(7684, role="gateway", exclude_pids={7684}, degraded=[])
    assert [p.pid for p in found] == [3924]


def test_discover_child_python_processes_traverses_non_shell_shim_and_stops_at_worker(monkeypatch):
    from v3core.runtime_integrity import contract

    tree = {
        4400: {"name": "hermes.exe", "exe": None, "children": [4401]},
        4401: {"ppid": 4400, "name": "uv.exe", "exe": "uv.exe", "cmdline": ["uv", "run", "hermes"], "children": [4402]},
        4402: {
            "ppid": 4401,
            "name": "python.exe",
            "exe": sys.executable,
            "cmdline": ["python", "-I", "-c", "import runpy; sys.argv=['hermes', 'gateway', 'run']"],
            "children": [4403],
        },
        4403: {"ppid": 4402, "name": "python.exe", "exe": sys.executable, "cmdline": ["python", "tool.py"], "children": []},
    }
    monkeypatch.setattr(contract, "psutil", _make_fake_psutil_tree(tree))
    found = contract._discover_child_python_processes(4400, role="gateway", exclude_pids={4400}, degraded=[])
    assert [p.pid for p in found] == [4402]


# ── degraded verdicts / AccessDenied ──────────────────────────────────────


def test_access_denied_process_env_is_unverified_and_skips_probe(tmp_path, monkeypatch):
    """When proc.environ() raises AccessDenied, the process must NOT be probed
    with an empty PYTHONPATH and the report must escalate to SEVERITY_WARN."""
    from v3core.runtime_integrity import contract
    from v3core.runtime_integrity.models import SEVERITY_WARN

    class _AccessDenied(PermissionError):
        pass

    access_denied_exc = getattr(contract.psutil, "AccessDenied", _AccessDenied)

    class _DeniedProc:
        def __init__(self):
            self.pid = 5101
            self.info = {
                "pid": 5101,
                "ppid": 1,
                "name": "python",
                "cmdline": ["python", "-m", "hermes_cli.main", "serve"],
                "create_time": 1_700_000_000.0,
                "exe": sys.executable,
            }

        def environ(self):
            raise access_denied_exc(5101)

        def cwd(self):
            return str(tmp_path)

    class _FakePsutil:
        @staticmethod
        def process_iter(_attrs):
            return [_DeniedProc()]

    sp = tmp_path / "sp"
    _write_package(sp, "APPROVED-BUILD")
    approved = approved_from_wheel(
        _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "APPROVED-BUILD"),
        tag="v4.26.1",
    )

    probe_calls: list[dict] = []

    def _forbid_probe(*args, **kwargs):
        probe_calls.append({"args": args, "kwargs": kwargs})
        raise AssertionError("probe_environment must not be called when env is unreadable")

    monkeypatch.setattr(contract, "psutil", _FakePsutil())
    monkeypatch.setattr(contract, "probe_environment", _forbid_probe)
    monkeypatch.setattr(contract, "_discover_child_python_processes", lambda *a, **kw: [])

    report = build_report(extra_roots=[sp], approved=approved)
    assert not probe_calls
    assert report.verdict == VERDICT_PROCESS_UNVERIFIED
    assert report.severity == SEVERITY_WARN
    assert len(report.live_processes) == 1
    assert report.live_processes[0].verdict == VERDICT_PROCESS_UNVERIFIED
    assert report.live_processes[0].severity == SEVERITY_WARN
    assert report.live_processes[0].resolution is None
    assert any("environment unreadable" in note for note in report.degraded)


def test_degraded_entries_escalate_healthy_to_warn_but_preserve_error_precedence(tmp_path, monkeypatch):
    """Non-empty degraded notes escalate HEALTHY to SEVERITY_WARN, while
    SHADOWED/MISMATCH keep SEVERITY_ERROR precedence."""
    from v3core.runtime_integrity import contract
    from v3core.runtime_integrity.models import (
        SEVERITY_ERROR,
        SEVERITY_WARN,
        VERDICT_MISMATCH,
    )

    sp_approved = tmp_path / "approved_sp"
    _write_package(sp_approved, "APPROVED-BUILD")
    sp_legacy = tmp_path / "legacy_sp"
    _write_package(sp_legacy, "LEGACY-BUILD")
    approved = approved_from_wheel(
        _make_wheel(tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl", "APPROVED-BUILD"),
        tag="v4.26.1",
    )

    # Case 1: healthy worker + degraded note (e.g., unreadable launcher env) -> HEALTHY + warn
    healthy_proc = _fake_process(pythonpath=str(sp_approved), role="serve", pid=5201)
    monkeypatch.setattr(
        contract,
        "discover_processes",
        lambda extra_pids=None: ([healthy_proc], ["pid 5200: environment unreadable"]),
    )
    r_warn = build_report(extra_roots=[sp_approved], approved=approved)
    assert r_warn.verdict == VERDICT_HEALTHY
    assert r_warn.severity == SEVERITY_WARN
    assert "pid 5200: environment unreadable" in r_warn.degraded

    # Case 2: shadowed worker + unreadable sibling -> SHADOWED + error (error beats warn)
    shadowed_proc = _fake_process(
        pythonpath=f"{sp_legacy}{os.pathsep}{sp_approved}", role="serve", pid=5202
    )
    unreadable_proc = _fake_process(pythonpath="", role="gateway", pid=5203)
    unreadable_proc.env_readable = False
    monkeypatch.setattr(
        contract,
        "discover_processes",
        lambda extra_pids=None: ([shadowed_proc, unreadable_proc], ["pid 5203: environment unreadable"]),
    )
    monkeypatch.setattr(contract, "_discover_child_python_processes", lambda *a, **kw: [])
    r_shadow = build_report(extra_roots=[sp_legacy, sp_approved], approved=approved)
    assert r_shadow.verdict == VERDICT_SHADOWED
    assert r_shadow.severity == SEVERITY_ERROR

    # Case 3: mismatched worker + unreadable sibling -> MISMATCH + error (error beats warn)
    mismatch_proc = _fake_process(pythonpath=str(sp_legacy), role="serve", pid=5204)
    monkeypatch.setattr(
        contract,
        "discover_processes",
        lambda extra_pids=None: ([mismatch_proc, unreadable_proc], ["pid 5203: environment unreadable"]),
    )
    r_mismatch = build_report(extra_roots=[sp_legacy], approved=approved)
    assert r_mismatch.verdict == VERDICT_MISMATCH
    assert r_mismatch.severity == SEVERITY_ERROR


# ── --deep full-scope wheel + probe parity ───────────────────────────────


def test_deep_scope_wheel_and_probe_parity_detects_non_critical_edits(tmp_path, monkeypatch):
    """Under --deep (SCOPE_FULL), wheel, copy, and live probe all hash non-cache
    files identically and catch edits to non-critical modules."""
    from types import SimpleNamespace
    from v3core import distribution_cli
    from v3core.runtime_integrity import contract
    from v3core.runtime_integrity.models import (
        INSTALL_TYPE_OFFICIAL_RELEASE,
        SEVERITY_ERROR,
        SEVERITY_INFO,
        VERDICT_MISMATCH,
    )

    sp = tmp_path / "site_packages"
    pkg = _write_package(sp, "APPROVED-BUILD")
    (pkg / "extra_helper.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
    # Cache artifacts must be excluded identically to fingerprint_directory / fingerprint_wheel.
    cache_dir = pkg / "__pycache__"
    cache_dir.mkdir(exist_ok=True)
    (cache_dir / "extra_helper.cpython-312.pyc").write_bytes(b"\x00\x01\x02")
    (pkg / "extra_helper.pyo").write_bytes(b"\x03\x04\x05")

    wheel = tmp_path / "rel" / "v3_core-4.0.0-py3-none-any.whl"
    wheel.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("v3core/__init__.py", "# fake v3core\nMARKER = 'APPROVED-BUILD'\n")
        z.writestr("v3core/embed_chunks.py", "# chunk helper\n")
        z.writestr("v3core/embedding.py", "# embedding\n")
        z.writestr("v3core/extra_helper.py", "VALUE = 1\n")
        z.writestr("v3_core-4.0.0.dist-info/METADATA", "Name: v3-core\nVersion: 4.0.0\n")

    approved_full = approved_from_wheel(wheel, tag="v4.26.1", scope=SCOPE_FULL)
    approved_crit = approved_from_wheel(wheel, tag="v4.26.1", scope=SCOPE_CRITICAL)
    assert approved_full.content_fingerprint != approved_crit.content_fingerprint

    proc = _fake_process(pythonpath=str(sp), role="serve", pid=5301)
    r_match = build_report(
        extra_roots=[sp],
        approved=approved_full,
        scope=SCOPE_FULL,
        processes=[proc],
    )
    assert r_match.verdict == VERDICT_HEALTHY
    assert r_match.severity == SEVERITY_INFO
    assert r_match.live_processes[0].resolution is not None
    assert r_match.live_processes[0].resolution.fingerprint_scope == SCOPE_FULL
    assert r_match.live_processes[0].resolution.fingerprint == approved_full.content_fingerprint
    v3core_copies = [c for c in r_match.copies if c.package == "v3core"]
    assert len(v3core_copies) == 1
    assert v3core_copies[0].install_type == INSTALL_TYPE_OFFICIAL_RELEASE

    # CLI _doctor_runtime --deep with matching wheel returns 0.
    monkeypatch.setattr(contract, "discover_processes", lambda extra_pids=None: ([proc], []))
    args = SimpleNamespace(
        wheel=str(wheel),
        tag="v4.26.1",
        runtime_deep=True,
        runtime_json=True,
    )
    assert distribution_cli._doctor_runtime(args) == 0

    # Edit only the non-critical file.
    (pkg / "extra_helper.py").write_text("VALUE = 2\n", encoding="utf-8", newline="\n")

    # Critical scope does not see the non-critical edit.
    r_crit = build_report(
        extra_roots=[sp],
        approved=approved_crit,
        scope=SCOPE_CRITICAL,
        processes=[proc],
    )
    assert r_crit.verdict == VERDICT_HEALTHY

    # Full scope detects the non-critical edit as a mismatch (and CLI exits 2).
    r_deep_mismatch = build_report(
        extra_roots=[sp],
        approved=approved_full,
        scope=SCOPE_FULL,
        processes=[proc],
    )
    assert r_deep_mismatch.verdict == VERDICT_MISMATCH
    assert r_deep_mismatch.severity == SEVERITY_ERROR
    assert distribution_cli._doctor_runtime(args) == 2


# ── POSIX and checkout source-tree discovery ─────────────────────────────


def test_discovery_finds_posix_site_packages_and_checkout_source_trees(tmp_path, monkeypatch):
    """candidate_roots and discover_copies find checkout src trees without
    doubling package names, and discover POSIX lib/python*/site-packages."""
    from v3core.runtime_integrity import candidate_roots, discover_copies
    from v3core.runtime_integrity.models import INSTALL_TYPE_SOURCE_TREE

    co = tmp_path / "repo"
    # Checkout source trees
    _write_package(co / "src" / "v3-core" / "src", "SRC-CORE")
    hermes_src = co / "src" / "v3-hermes-plugin" / "src" / "v3hermes"
    hermes_src.mkdir(parents=True, exist_ok=True)
    (hermes_src / "__init__.py").write_text("# v3hermes src\n", encoding="utf-8", newline="\n")

    # POSIX venv site-packages
    posix_venv_sp = co / "venv" / "lib" / "python3.11" / "site-packages"
    _write_package(posix_venv_sp, "VENV-POSIX")

    # POSIX checkout .hermes-runtime site-packages
    posix_co_rt_sp = co / ".hermes-runtime" / "python" / "cpython-3.11.9" / "lib" / "python3.11" / "site-packages"
    _write_package(posix_co_rt_sp, "CO-RT-POSIX")

    # POSIX home .hermes-runtime site-packages
    fake_home = tmp_path / "home"
    posix_home_rt_sp = (
        fake_home / ".hermes-runtime" / "python" / "cpython-3.12.0" / "lib" / "python3.12" / "site-packages"
    )
    _write_package(posix_home_rt_sp, "HOME-RT-POSIX")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    roots = candidate_roots(checkout=co)
    root_paths = {p.resolve() for p, _ in roots}
    assert (co / "src" / "v3-core" / "src").resolve() in root_paths
    assert (co / "src" / "v3-hermes-plugin" / "src").resolve() in root_paths
    assert posix_venv_sp.resolve() in root_paths
    assert posix_co_rt_sp.resolve() in root_paths
    assert posix_home_rt_sp.resolve() in root_paths

    copies = discover_copies(checkout=co)
    by_pkg_and_root = {(c.package, Path(c.package_root).resolve()): c for c in copies}

    assert ("v3core", (co / "src" / "v3-core" / "src" / "v3core").resolve()) in by_pkg_and_root
    assert by_pkg_and_root[("v3core", (co / "src" / "v3-core" / "src" / "v3core").resolve())].install_type == INSTALL_TYPE_SOURCE_TREE
    assert ("v3hermes", hermes_src.resolve()) in by_pkg_and_root
    assert by_pkg_and_root[("v3hermes", hermes_src.resolve())].install_type == INSTALL_TYPE_SOURCE_TREE
    assert ("v3core", (posix_venv_sp / "v3core").resolve()) in by_pkg_and_root
    assert ("v3core", (posix_co_rt_sp / "v3core").resolve()) in by_pkg_and_root
    assert ("v3core", (posix_home_rt_sp / "v3core").resolve()) in by_pkg_and_root

