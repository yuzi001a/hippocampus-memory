"""Report assembly: process discovery + per-process resolution + verdict.

Orchestration only; all logic lives in the sibling modules. Read-only.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from .discovery import discover_copies
from .identity import SCOPE_CRITICAL, capabilities_from_wheel, wheel_file_sha256, fingerprint_wheel
from .models import (
    ApprovedArtifact,
    IntegrityReport,
    ProcessInfo,
    ProcessResolution,
    SEVERITY_ERROR,
    SEVERITY_INFO,
    SEVERITY_WARN,
    VERDICT_EDITABLE,
    VERDICT_HEALTHY,
    VERDICT_MISMATCH,
    VERDICT_PROCESS_UNVERIFIED,
    VERDICT_SHADOWED,
    worst_severity,
)
from .resolver import probe_environment
from .shadow import annotate_states, find_copy_for_resolution, verdict_for_process

try:  # psutil is present on supported Hermes hosts; degrade gracefully otherwise.
    import psutil  # type: ignore
except Exception:  # pragma: no cover - environment dependent
    psutil = None


def approved_from_wheel(
    wheel_path: str | Path,
    *,
    tag: str | None = None,
    source: str = "official_release",
    scope: str = SCOPE_CRITICAL,
) -> ApprovedArtifact:
    """Compute the approved identity from a wheel file (no network needed)."""
    p = Path(wheel_path)
    fp, n = fingerprint_wheel(p, "v3core", scope=scope)
    return ApprovedArtifact(
        source=source,
        wheel_path=str(p),
        wheel_filename=p.name,
        wheel_sha256=wheel_file_sha256(p),
        tag=tag,
        content_fingerprint=fp,
        capabilities=capabilities_from_wheel(p, "v3core"),
        notes=[f"{scope} fingerprint over {n} files"] if fp else ["wheel has no v3core package"],
    )


def _role_for_cmdline(cmd: str) -> str | None:
    cl = cmd.lower()
    if "hermes_cli.main" not in cl and "hermes" not in cl:
        return None
    if (
        " gateway " in cl
        or cl.rstrip().endswith("gateway run")
        or "gateway run" in cl
        or (("'gateway'" in cl or '"gateway"' in cl) and ("'run'" in cl or '"run"' in cl))
    ):
        return "gateway"
    if (
        " serve " in cl
        or cl.rstrip().endswith("serve")
        or "serve --host" in cl
        or "'serve'" in cl
        or '"serve"' in cl
    ):
        return "serve"
    return None


def _is_python_executable(exe: str | None) -> bool:
    return bool(exe and "python" in exe.lower() and Path(exe).exists())


_SHELL_BASENAMES = frozenset({
    "cmd",
    "powershell",
    "pwsh",
    "bash",
    "sh",
    "zsh",
    "fish",
    "dash",
    "ash",
    "conhost",
    "wt",
    "windowsterminal",
    "mintty",
    "git-bash",
    "wsl",
})


def _is_shell_executable(name: str, exe: str | None) -> bool:
    candidates = []
    if name:
        candidates.append(name.strip().lower())
    if exe:
        candidates.append(Path(exe).name.strip().lower())
    for raw in candidates:
        stem = raw[:-4] if raw.endswith(".exe") else raw
        if stem in _SHELL_BASENAMES:
            return True
    return False


def _is_doctor_or_probe_cmdline(cmd: str) -> bool:
    padded = f" {cmd.lower()} "
    return any(
        tok in padded
        for tok in (" doctor ", "--runtime", "v3core.cli", "__probe_json__", " pytest ")
    )


def _build_process_info(proc, *, role: str, degraded: list[str]) -> ProcessInfo | None:
    try:
        info = proc.info if hasattr(proc, "info") else None
        if info is None:
            info = proc.as_dict(attrs=["pid", "ppid", "name", "cmdline", "create_time", "exe"])
        cmd = " ".join(info.get("cmdline") or [])
        env: dict = {}
        env_readable = True
        cwd = None
        try:
            env = proc.environ()
        except Exception:
            env_readable = False
            degraded.append(f"pid {info['pid']}: environment unreadable")
        try:
            cwd = proc.cwd()
        except Exception:
            cwd = None
        path_val = env.get("PATH", "")
        return ProcessInfo(
            role=role,
            pid=info["pid"],
            ppid=info.get("ppid"),
            name=info.get("name") or "",
            executable=info.get("exe"),
            cmdline=cmd[:400],
            cwd=cwd,
            pythonpath=env.get("PYTHONPATH", ""),
            virtual_env=env.get("VIRTUAL_ENV", ""),
            path_present=bool(path_val),
            path_entry_count=(path_val.count(os.pathsep) + 1) if path_val else 0,
            started_at=dt.datetime.fromtimestamp(info["create_time"]).strftime("%Y-%m-%d %H:%M:%S") if info.get("create_time") else None,
            env_readable=env_readable,
        )
    except Exception:
        return None


def _discover_child_python_processes(
    parent_pid: int,
    *,
    role: str,
    exclude_pids: set[int],
    degraded: list[str],
) -> list[ProcessInfo]:
    """Return bounded child Python worker processes of a launcher PID.

    Traverses at most 2 hops through non-shell launcher shims (e.g. ``uv.exe`` /
    ``hermes.exe``) and stops descending as soon as a Python worker is found so
    terminal tool-call Python subprocesses spawned by the worker are never
    adopted as gateway/serve workers.
    """
    if psutil is None:
        return []
    try:
        root_proc = psutil.Process(parent_pid)
    except Exception:
        return []
    out: list[ProcessInfo] = []
    self_pid = os.getpid()
    queue: list[tuple[object, int]] = [(root_proc, 0)]
    visited: set[int] = {parent_pid}
    while queue:
        cur_proc, depth = queue.pop(0)
        if depth >= 2:
            continue
        try:
            direct_children = cur_proc.children(recursive=False)
        except Exception:
            continue
        for cp in direct_children:
            try:
                cpid = cp.pid
            except Exception:
                continue
            if cpid in visited or cpid in exclude_pids or cpid == self_pid:
                continue
            visited.add(cpid)
            try:
                name = cp.name() or ""
            except Exception:
                name = ""
            try:
                exe = cp.exe()
            except Exception:
                exe = None
            try:
                cmd = " ".join(cp.cmdline() or [])
            except Exception:
                cmd = ""
            if _is_doctor_or_probe_cmdline(cmd) or _is_shell_executable(name, exe):
                continue
            if _is_python_executable(exe):
                pi = _build_process_info(cp, role=role, degraded=degraded)
                if pi is not None:
                    out.append(pi)
                # Stop at the Python worker; never descend into its tool subprocesses.
                continue
            if depth + 1 < 2:
                queue.append((cp, depth + 1))
    out.sort(key=lambda x: x.pid)
    return out


def _augment_copies_for_resolution(
    copies: list,
    resolution,
    *,
    approved: ApprovedArtifact | None,
    scope: str,
) -> None:
    """Ensure the active generation site-packages of a probed child is in ``copies``."""
    if resolution.v3core_file is None or find_copy_for_resolution(copies, resolution) is not None:
        return
    pkg_root = (
        Path(resolution.v3core_package_root)
        if resolution.v3core_package_root
        else Path(resolution.v3core_file).parent
    )
    site_root = pkg_root.parent
    if not site_root.is_dir():
        return
    existing = {
        (c.package, c.package_root.replace("\\", "/").lower())
        for c in copies
    }
    for c in discover_copies(extra_roots=[site_root], approved=approved, scope=scope):
        key = (c.package, c.package_root.replace("\\", "/").lower())
        if key not in existing:
            copies.append(c)
            existing.add(key)


def _descendant_v3core_resolutions(
    launcher_pid: int,
    resolutions: list[ProcessResolution],
    discovered_parent_map: dict[int, int],
) -> list[ProcessResolution]:
    """Find probed descendant processes that actually resolve ``v3core``."""
    ppid_map = {pr.process.pid: pr.process.ppid for pr in resolutions}
    matched: list[ProcessResolution] = []
    for pr in resolutions:
        pid = pr.process.pid
        if pid == launcher_pid or pr.resolution is None or pr.resolution.v3core_file is None:
            continue
        if discovered_parent_map.get(pid) == launcher_pid:
            matched.append(pr)
            continue
        cur_ppid = pr.process.ppid
        visited: set[int] = {pid}
        for _ in range(6):
            if cur_ppid is None or cur_ppid <= 0 or cur_ppid in visited:
                break
            if cur_ppid == launcher_pid:
                matched.append(pr)
                break
            visited.add(cur_ppid)
            cur_ppid = ppid_map.get(cur_ppid)
    return matched


def discover_processes(extra_pids: list[int] | None = None) -> tuple[list[ProcessInfo], list[str]]:
    """Discover Hermes production processes. Returns (processes, degraded_notes)."""
    degraded: list[str] = []
    out: list[ProcessInfo] = []
    if psutil is None:
        degraded.append("psutil unavailable: live process discovery skipped")
        return out, degraded
    wanted_extra = set(extra_pids or [])
    self_pid = os.getpid()
    for p in psutil.process_iter(["pid", "ppid", "name", "cmdline", "create_time", "exe"]):
        try:
            info = p.info
            if info["pid"] == self_pid:
                continue
            cmd = " ".join(info.get("cmdline") or [])
            role = _role_for_cmdline(cmd)
            if role is None and info["pid"] not in wanted_extra:
                continue
            if role is not None and info["pid"] not in wanted_extra and _is_doctor_or_probe_cmdline(cmd):
                continue
            if role is None:
                role = "worker"
            pi = _build_process_info(p, role=role, degraded=degraded)
            if pi is not None:
                out.append(pi)
        except Exception:
            continue
    out.sort(key=lambda x: (x.role, x.pid))
    return out, degraded


def _probe_python_for(proc: ProcessInfo) -> str | None:
    exe = proc.executable
    if _is_python_executable(exe):
        return exe
    return None


def build_report(
    *,
    hermes_home: str | Path | None = None,
    checkout: str | Path | None = None,
    extra_roots: list[str | Path] | None = None,
    approved: ApprovedArtifact | None = None,
    scope: str = SCOPE_CRITICAL,
    extra_pids: list[int] | None = None,
    probe_timeout: float = 120.0,
    processes: list[ProcessInfo] | None = None,
) -> IntegrityReport:
    """Build the full integrity report. All paths optional; missing pieces
    are reported as degraded, never guessed."""
    degraded: list[str] = []
    hh = Path(hermes_home) if hermes_home else None
    co = Path(checkout) if checkout else None
    extra = [Path(p) for p in (extra_roots or [])]

    # Layer B — copies
    copies = discover_copies(hermes_home=hh, checkout=co, extra_roots=extra, approved=approved, scope=scope)

    # Layer D — live processes (or caller-supplied)
    live_discovery = processes is None
    if live_discovery:
        procs, proc_degraded = discover_processes(extra_pids=extra_pids)
        degraded.extend(proc_degraded)
    else:
        procs = processes

    # Layer C per process — probe under each process's EXACT environment.
    probed: list[ProcessResolution] = []
    seen_pids: set[int] = set()
    discovered_parent_map: dict[int, int] = {}
    for proc in procs:
        seen_pids.add(proc.pid)
        if not getattr(proc, "env_readable", True):
            probed.append(ProcessResolution(
                process=proc, resolution=None,
                verdict=VERDICT_PROCESS_UNVERIFIED, severity=SEVERITY_WARN,
                notes=["process environment unreadable; cannot verify PYTHONPATH"],
            ))
            continue
        py = _probe_python_for(proc)
        if py is None:
            probed.append(ProcessResolution(
                process=proc, resolution=None,
                verdict=VERDICT_PROCESS_UNVERIFIED, severity=SEVERITY_WARN,
                notes=["no usable python executable recorded for this process"],
            ))
            continue
        probe_kwargs: dict = {"pythonpath": proc.pythonpath, "cwd": proc.cwd, "timeout": probe_timeout}
        if scope != SCOPE_CRITICAL:
            probe_kwargs["scope"] = scope
        res = probe_environment(py, **probe_kwargs)
        if live_discovery and res.v3core_file is not None:
            _augment_copies_for_resolution(copies, res, approved=approved, scope=scope)
        verdict, severity, notes, details = verdict_for_process(
            res, copies, approved, process_started=proc.started_at
        )
        pr = ProcessResolution(process=proc, resolution=res, verdict=verdict, severity=severity, notes=notes)
        if details:
            pr.notes = pr.notes + [f"{k}={v}" for k, v in sorted(details.items())]
        probed.append(pr)

    # Live child-worker discovery pass: follow launcher -> generation-venv child.
    if live_discovery:
        for pr in list(probed):
            if pr.process.role not in ("gateway", "serve"):
                continue
            if pr.resolution is not None and pr.resolution.v3core_file is not None:
                continue
            if _descendant_v3core_resolutions(pr.process.pid, probed, discovered_parent_map):
                continue
            child_procs = _discover_child_python_processes(
                pr.process.pid,
                role=pr.process.role,
                exclude_pids=seen_pids,
                degraded=degraded,
            )
            for cproc in child_procs:
                seen_pids.add(cproc.pid)
                if not getattr(cproc, "env_readable", True):
                    probed.append(ProcessResolution(
                        process=cproc,
                        resolution=None,
                        verdict=VERDICT_PROCESS_UNVERIFIED,
                        severity=SEVERITY_WARN,
                        notes=["process environment unreadable; cannot verify PYTHONPATH"],
                    ))
                    continue
                c_probe_kwargs: dict = {
                    "pythonpath": cproc.pythonpath,
                    "cwd": cproc.cwd,
                    "timeout": probe_timeout,
                }
                if scope != SCOPE_CRITICAL:
                    c_probe_kwargs["scope"] = scope
                cres = probe_environment(cproc.executable, **c_probe_kwargs)
                if cres.v3core_file is None:
                    continue
                _augment_copies_for_resolution(copies, cres, approved=approved, scope=scope)
                c_verdict, c_severity, c_notes, c_details = verdict_for_process(
                    cres, copies, approved, process_started=cproc.started_at
                )
                cpr = ProcessResolution(
                    process=cproc,
                    resolution=cres,
                    verdict=c_verdict,
                    severity=c_severity,
                    notes=c_notes,
                )
                if c_details:
                    cpr.notes = cpr.notes + [f"{k}={v}" for k, v in sorted(c_details.items())]
                probed.append(cpr)
                discovered_parent_map[cproc.pid] = pr.process.pid

    # Launcher delegation collapse pass: only collapse launchers with a verified-v3core child.
    delegated_launcher_pids: set[int] = set()
    delegated_launchers: list[dict] = []
    for pr in probed:
        if pr.process.role not in ("gateway", "serve"):
            continue
        if pr.resolution is not None and pr.resolution.v3core_file is not None:
            continue
        children = _descendant_v3core_resolutions(pr.process.pid, probed, discovered_parent_map)
        if not children:
            continue
        delegated_launcher_pids.add(pr.process.pid)
        delegated_launchers.append({
            "role": pr.process.role,
            "pid": pr.process.pid,
            "name": pr.process.name,
            "executable": pr.process.executable,
            "delegated_to_pids": sorted(c.process.pid for c in children),
        })
        note = f"delegated_from_launcher_pid={pr.process.pid}"
        for c in children:
            if note not in c.notes:
                c.notes.append(note)

    process_resolutions: list[ProcessResolution] = [
        pr for pr in probed if pr.process.pid not in delegated_launcher_pids
    ]

    annotate_states(copies, process_resolutions, approved)

    # Aggregate
    verdicts = [pr.verdict for pr in process_resolutions]
    if VERDICT_EDITABLE in verdicts:
        verdict, severity = VERDICT_EDITABLE, SEVERITY_ERROR
    elif VERDICT_SHADOWED in verdicts:
        verdict, severity = VERDICT_SHADOWED, SEVERITY_ERROR
    elif VERDICT_MISMATCH in verdicts:
        verdict, severity = VERDICT_MISMATCH, SEVERITY_ERROR
    elif VERDICT_PROCESS_UNVERIFIED in verdicts:
        verdict, severity = VERDICT_PROCESS_UNVERIFIED, SEVERITY_WARN
    elif verdicts and all(v == VERDICT_HEALTHY for v in verdicts):
        verdict, severity = VERDICT_HEALTHY, SEVERITY_INFO
        # Escalate when any process reported warn-level conditions even
        # though its content matches (e.g. stale process: the disk was
        # upgraded but the process has not been restarted yet). A host in
        # that state must not read as a clean PASS.
        per_proc_worst = worst_severity([pr.severity for pr in process_resolutions])
        if per_proc_worst == SEVERITY_WARN or degraded:
            severity = SEVERITY_WARN
    else:
        verdict, severity = VERDICT_PROCESS_UNVERIFIED, SEVERITY_WARN
        if not verdicts:
            degraded.append("no live processes discovered to verify")

    v3core_copies = [c for c in copies if c.package == "v3core"]
    duplicate_approved = sum(1 for c in v3core_copies if c.state in ("duplicate",)) if approved else 0
    details = {
        "copy_count_v3core": len(v3core_copies),
        "duplicate_approved_copies": duplicate_approved,
        "editable_marker_copies": [c.package_root for c in copies if c.install_type in ("editable", "source_tree")],
        "delegated_launchers": delegated_launchers,
    }
    summary = {
        VERDICT_HEALTHY: "runtime verified: live processes resolve to approved content",
        VERDICT_SHADOWED: "integrity violation: live processes resolve to non-approved content while an approved copy is shadowed",
        VERDICT_MISMATCH: "integrity violation: live content does not match the approved artifact",
        VERDICT_EDITABLE: "integrity violation: live processes load an editable/source-tree install",
        VERDICT_PROCESS_UNVERIFIED: "runtime verification incomplete (unverified processes or missing approved artifact)",
    }.get(verdict, "runtime verdict unknown")

    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")
    report = IntegrityReport(
        generated_at=now,
        host={
            "platform": os.name,
            "python": os.sys.version.split()[0],
            "hermes_home": str(hh) if hh else None,
            "checkout": str(co) if co else None,
        },
        approved=approved,
        copies=copies,
        live_processes=process_resolutions,
        verdict=verdict,
        severity=severity,
        summary=summary,
        details=details,
        evidence_scopes=["live_process"] if process_resolutions else ["integration"],
        degraded=degraded,
    )
    return report
