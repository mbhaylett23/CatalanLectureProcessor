"""Check that a deployable tree contains no operational debris.

This is intended for release/package validation, not for hiding current local
state. It should fail against today's dirty development checkout until Phase 0
cleanup is complete.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
from pathlib import Path


FORBIDDEN_FILES = {
    "share_url.txt",
    "auth/users.json",
}

FORBIDDEN_DIRS = {
    "outputs",
}

FORBIDDEN_PATTERNS = {
    ".env",
    "*.env",
    "*.env.*",
    "*.log",
    ".git/refs/**/desktop.ini",
    ".git/refs/desktop.ini",
}

FORBIDDEN_TEXT = {
    "mbruynshaylett" + "@" + "gmail.com": "personal Gmail address",
}

FORBIDDEN_REGEX = {
    re.compile(r"https?://\S*" + "gradio" + r"\." + "live"): (
        "public Gradio tunnel URL"
    ),
}

STARTUP_SURFACES = {
    ".bat",
    ".cmd",
    ".command",
    ".env",
    ".ps1",
    ".sh",
    ".vbs",
}

FORBIDDEN_STARTUP_FLAGS = {
    "ENABLE_PUBLIC_SHARE=1": "unsafe public-share startup flag",
    "ALLOW_INSECURE_NO_AUTH=1": "unsafe no-auth startup flag",
}

SKIP_DIRS = {
    ".git/objects",
    ".git/logs",
    ".git/hooks",
    ".git/info",
    ".git/modules",
    ".git",
    "docs/historical",
    ".pytest_cache",
    "__pycache__",
    "venv",
}


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _is_skipped_dir(rel: str) -> bool:
    return any(rel == item or rel.startswith(f"{item}/") for item in SKIP_DIRS)


def _is_startup_surface(path: Path) -> bool:
    return path.suffix.lower() in STARTUP_SURFACES or path.name.lower() == ".env"


def find_debris(root: Path) -> list[str]:
    findings: list[str] = []
    root = root.resolve()

    for rel_file in sorted(FORBIDDEN_FILES):
        if (root / rel_file).exists():
            findings.append(f"forbidden file present: {rel_file}")

    for rel_dir in sorted(FORBIDDEN_DIRS):
        if (root / rel_dir).is_dir():
            findings.append(f"forbidden directory present: {rel_dir}/")

    refs_dir = root / ".git" / "refs"
    if refs_dir.is_dir():
        for path in refs_dir.rglob("desktop.ini"):
            findings.append(
                f"forbidden path pattern present: {_rel(path, root)}"
            )

    for dirpath, dirnames, filenames in os.walk(root):
        current_dir = Path(dirpath)
        current_rel = "." if current_dir == root else _rel(current_dir, root)

        dirnames[:] = [
            name
            for name in dirnames
            if not _is_skipped_dir(
                name if current_rel == "." else f"{current_rel}/{name}"
            )
        ]

        for filename in filenames:
            path = current_dir / filename
            rel = _rel(path, root)
            if any(fnmatch.fnmatch(rel, pattern) for pattern in FORBIDDEN_PATTERNS):
                findings.append(f"forbidden path pattern present: {rel}")
                continue
            if _is_skipped_dir(rel):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for needle, label in FORBIDDEN_TEXT.items():
                if needle in text:
                    findings.append(f"forbidden text present in {rel}: {label}")
            for pattern, label in FORBIDDEN_REGEX.items():
                if pattern.search(text):
                    findings.append(f"forbidden text present in {rel}: {label}")
            if _is_startup_surface(path):
                for needle, label in FORBIDDEN_STARTUP_FLAGS.items():
                    if needle in text:
                        findings.append(f"forbidden text present in {rel}: {label}")

    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        default=".",
        help="Deployable tree to inspect. Defaults to current directory.",
    )
    args = parser.parse_args()

    findings = find_debris(Path(args.root))
    if findings:
        print("Deployable debris check failed:")
        for finding in findings:
            print(f"- {finding}")
        return 1

    print("Deployable debris check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
