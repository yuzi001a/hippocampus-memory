"""LongMemEval five-ability offline recall benchmark harness."""
from __future__ import annotations

from .adapter import LongMemEvalCaseRecord, run_question, run_questions
from .dataset import (
    ABILITIES,
    LongMemEvalDataset,
    LongMemEvalQuestion,
    LongMemEvalSession,
    LongMemEvalSourceError,
    LongMemEvalTurn,
    load_longmemeval,
    normalize_ability,
    sha256_file,
    verify_source,
)
from .manifest import (
    MANIFEST_BUILDER_VERSION,
    PINNED_MANIFESTS,
    SYNTHETIC_CI_FIXTURE_PATH,
    SYNTHETIC_CI_FIXTURE_SHA256,
    LongMemEvalManifest,
    ManifestError,
    build_manifest,
    load_manifest_sha256,
    verify_pinned_source,
)
from .metrics import (
    ALL_FAILURE_LABELS,
    LongMemEvalMetricsReport,
    classify_case_failure,
    compute_metrics,
)

__all__ = [
    "ABILITIES",
    "ALL_FAILURE_LABELS",
    "MANIFEST_BUILDER_VERSION",
    "PINNED_MANIFESTS",
    "SYNTHETIC_CI_FIXTURE_PATH",
    "SYNTHETIC_CI_FIXTURE_SHA256",
    "LongMemEvalCaseRecord",
    "LongMemEvalDataset",
    "LongMemEvalManifest",
    "LongMemEvalMetricsReport",
    "LongMemEvalQuestion",
    "LongMemEvalSession",
    "LongMemEvalSourceError",
    "LongMemEvalTurn",
    "ManifestError",
    "build_manifest",
    "classify_case_failure",
    "compute_metrics",
    "load_longmemeval",
    "load_manifest_sha256",
    "normalize_ability",
    "run_question",
    "run_questions",
    "sha256_file",
    "verify_pinned_source",
    "verify_source",
]
