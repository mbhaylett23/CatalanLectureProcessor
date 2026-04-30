"""Output retention janitor for persisted lecture artifacts."""

from __future__ import annotations

import logging
import os
import re
import shutil
import time
from pathlib import Path

from core.paths import OUTPUT_DIR
from core.security import is_iqs_mode, redact_secrets

logger = logging.getLogger(__name__)

_DATED_LECTURE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_.+")
_SECONDS_PER_DAY = 24 * 60 * 60


def _resolved(path: str | os.PathLike[str]) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _validate_output_dir(output_dir: str, *, dry_run: bool) -> Path:
    if is_iqs_mode() and not os.environ.get("LECTURE_OUTPUT_DIR", "").strip():
        raise RuntimeError("LECTURE_OUTPUT_DIR must be set when IQS_MODE=1.")

    candidate = _resolved(output_dir)
    configured = _resolved(OUTPUT_DIR)
    if not dry_run and candidate != configured:
        raise ValueError(
            "Refusing to prune outside configured LECTURE_OUTPUT_DIR "
            f"({configured})."
        )
    return candidate


def _detail(action: str, path: Path, reason: str = "") -> dict[str, str]:
    item = {"action": action, "path": str(path)}
    if reason:
        item["reason"] = reason
    return item


def prune_outputs(
    output_dir: str,
    retention_days: int = 30,
    *,
    dry_run: bool = False,
) -> dict:
    """Prune dated lecture output folders older than ``retention_days``.

    Only immediate per-user child folders and their immediate dated lecture
    child folders are inspected. Symlinks are skipped rather than followed.
    """
    if retention_days < 0:
        raise ValueError("retention_days must be non-negative.")

    root = _validate_output_dir(output_dir, dry_run=dry_run)
    summary = {
        "scanned": 0,
        "pruned": 0,
        "skipped": 0,
        "errors": 0,
        "details": [],
    }
    if not root.exists():
        summary["skipped"] += 1
        summary["details"].append(_detail("skip", root, "output_dir_missing"))
        return summary
    if not root.is_dir():
        raise ValueError(f"Output path is not a directory: {root}")

    cutoff = time.time() - (retention_days * _SECONDS_PER_DAY)
    for user_root in root.iterdir():
        if user_root.is_symlink() or not user_root.is_dir():
            summary["skipped"] += 1
            summary["details"].append(_detail("skip", user_root, "not_user_directory"))
            continue

        for lecture_dir in user_root.iterdir():
            if lecture_dir.is_symlink() or not lecture_dir.is_dir():
                summary["skipped"] += 1
                summary["details"].append(_detail("skip", lecture_dir, "not_directory"))
                continue
            if not _DATED_LECTURE_DIR_RE.match(lecture_dir.name):
                summary["skipped"] += 1
                summary["details"].append(_detail("skip", lecture_dir, "not_dated_lecture_folder"))
                continue

            summary["scanned"] += 1
            try:
                mtime = lecture_dir.stat(follow_symlinks=False).st_mtime
            except OSError as exc:
                summary["errors"] += 1
                summary["details"].append(_detail("error", lecture_dir, str(exc)))
                continue

            if mtime >= cutoff:
                summary["details"].append(_detail("keep", lecture_dir, "within_retention"))
                continue

            action = "would_prune" if dry_run else "prune"
            logger.info("%s output folder: %s", action, redact_secrets(str(lecture_dir)))
            if dry_run:
                summary["pruned"] += 1
                summary["details"].append(_detail(action, lecture_dir, "older_than_retention"))
                continue

            try:
                shutil.rmtree(lecture_dir)
                summary["pruned"] += 1
                summary["details"].append(_detail(action, lecture_dir, "older_than_retention"))
            except OSError as exc:
                summary["errors"] += 1
                summary["details"].append(_detail("error", lecture_dir, str(exc)))

    return summary
