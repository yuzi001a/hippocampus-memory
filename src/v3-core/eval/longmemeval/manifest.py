"""LongMemEval pinned SHA-256 manifest builder and verifier.

Modeled on ``eval.locomo_recall_v2.manifest``. Records source identity,
counts, ability distribution, row hashes, and non-secret metadata.
Raw third-party LongMemEval dumps are NEVER committed to git; external
files are verified against pinned SHA-256 digests before loading.

Standard library only — zero external dependencies.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .dataset import (  # noqa: F401
    LongMemEvalDataset,
    LongMemEvalSourceError,
    sha256_file,
    verify_source,
)

MANIFEST_BUILDER_VERSION = "longmemeval-manifest-0.1.0"
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

SYNTHETIC_CI_FIXTURE_PATH = str(
    (Path(__file__).resolve().parent / "fixtures" / "synthetic_ci_fixture.json")
)
SYNTHETIC_CI_FIXTURE_SHA256 = (
    "346179b99dda0dcdb7caacb7bbbfc3f8bbee4253389157d6265dc77fcfb8d6a9"
)

#: Pinned dataset manifests. Only the tiny synthetic CI fixture lives in git;
#: external official datasets require the caller to supply the local file path
#: and its pinned SHA-256 digest (or a manifest JSON file).
PINNED_MANIFESTS: dict[str, dict[str, Any]] = {
    "synthetic_ci_v1": {
        "name": "longmemeval_synthetic_ci_v1",
        "kind": "synthetic_ci_fixture",
        "sha256": SYNTHETIC_CI_FIXTURE_SHA256,
        "expected_questions": 15,
        "bundled_path": SYNTHETIC_CI_FIXTURE_PATH,
    },
}


class ManifestError(ValueError):
    """Raised when manifest construction or lookup receives invalid inputs."""


@dataclasses.dataclass(frozen=True)
class LongMemEvalManifest:
    source: dict[str, Any]
    counts: dict[str, int]
    ability_counts: dict[str, int]
    builder_version: str
    row_hashes: dict[str, str]
    commit_sha: str
    provider_id: str
    model_id: str
    embedding_dim: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def stable_hash(payload: Any) -> str:
    """Return canonical SHA-256 hex digest of a JSON-serializable payload."""
    blob = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _coerce_commit_sha(raw: str | None) -> str:
    if raw is None:
        return ""
    s = str(raw).strip().lower()
    if not s:
        return ""
    if not _COMMIT_SHA_RE.match(s):
        raise ManifestError(f"commit_sha must be a 40-char hex digest or empty (got {raw!r})")
    return s


def _coerce_opaque_id(value: str | None, field_name: str) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if "://" in s or "@" in s:
        raise ManifestError(
            f"{field_name} must not contain URL/credential-like characters"
        )
    return s


def load_manifest_sha256(manifest_path: str) -> str:
    """Read a pinned SHA-256 digest from a JSON manifest file."""
    if not os.path.isfile(manifest_path):
        raise LongMemEvalSourceError(f"Manifest file not found: {manifest_path!r}")
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except json.JSONDecodeError as exc:
        raise LongMemEvalSourceError(
            f"Invalid JSON in manifest {os.path.basename(manifest_path)!r}: "
            f"line {exc.lineno} col {exc.colno}"
        ) from None
    if not isinstance(obj, dict):
        raise LongMemEvalSourceError("Manifest JSON must be an object")
    sha = obj.get("sha256")
    if not sha and isinstance(obj.get("source"), dict):
        sha = obj["source"].get("sha256")
    if not isinstance(sha, str) or not sha.strip():
        raise LongMemEvalSourceError("Manifest JSON missing 'sha256' or 'source.sha256'")
    return sha.strip().lower()


def verify_pinned_source(path: str, *, manifest_key: str | None = None, expected_sha256: str | None = None) -> str:
    """Verify ``path`` against a pinned manifest key or explicit SHA-256 digest."""
    digest = expected_sha256
    if manifest_key:
        entry = PINNED_MANIFESTS.get(manifest_key)
        if entry is None:
            raise ManifestError(f"Unknown pinned manifest key: {manifest_key!r}")
        digest = entry["sha256"]
    return verify_source(path, digest or "")


def build_manifest(
    dataset: LongMemEvalDataset,
    *,
    commit_sha: str | None = None,
    provider_id: str | None = None,
    model_id: str | None = None,
    embedding_dim: int = 0,
    source_kind: str = "external",
) -> LongMemEvalManifest:
    """Build a deterministic, secret-free manifest for a loaded LongMemEval dataset."""
    commit = _coerce_commit_sha(commit_sha)
    pid = _coerce_opaque_id(provider_id, "provider_id")
    mid = _coerce_opaque_id(model_id, "model_id")
    if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool) or embedding_dim < 0:
        raise ManifestError(f"embedding_dim must be a non-negative int (got {embedding_dim!r})")

    row_hashes = {
        q.question_id: q.source_hash
        for q in sorted(dataset.questions, key=lambda x: x.question_id)
    }
    return LongMemEvalManifest(
        source={
            "name": "longmemeval",
            "kind": str(source_kind),
            "path": os.path.abspath(dataset.source_path),
            "sha256": dataset.source_sha256,
            "bytes": int(dataset.source_bytes),
        },
        counts={
            "question_count": len(dataset.questions),
            "session_count": int(dataset.session_count),
            "turn_count": int(dataset.turn_count),
        },
        ability_counts=dict(sorted(dataset.ability_counts.items())),
        builder_version=MANIFEST_BUILDER_VERSION,
        row_hashes=row_hashes,
        commit_sha=commit,
        provider_id=pid,
        model_id=mid,
        embedding_dim=int(embedding_dim),
    )


__all__ = [
    "MANIFEST_BUILDER_VERSION",
    "PINNED_MANIFESTS",
    "SYNTHETIC_CI_FIXTURE_PATH",
    "SYNTHETIC_CI_FIXTURE_SHA256",
    "LongMemEvalManifest",
    "ManifestError",
    "build_manifest",
    "load_manifest_sha256",
    "sha256_file",
    "stable_hash",
    "verify_pinned_source",
    "verify_source",
]
