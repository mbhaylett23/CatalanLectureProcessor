"""Run the lecture output retention janitor."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.paths import OUTPUT_DIR  # noqa: E402
from core.retention import prune_outputs  # noqa: E402
from core.security import is_iqs_mode, validate_log_dir  # noqa: E402


def _configure_logging() -> Path:
    log_dir = Path(validate_log_dir(is_iqs_mode()))
    log_path = log_dir / f"retention-{datetime.now():%Y%m%d}.log"
    logging.basicConfig(
        filename=str(log_path),
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return log_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Report deletions without removing folders.")
    parser.add_argument("--retention-days", type=int, default=30, help="Retention threshold in days.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary.")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Output directory to prune.")
    parser.add_argument(
        "--force-override",
        action="store_true",
        help="Allow --output-dir override in IQS mode for emergency operator use.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configured_output_dir = str(Path(OUTPUT_DIR).expanduser().resolve(strict=False))
    requested_output_dir = str(Path(args.output_dir).expanduser().resolve(strict=False))
    override_requested = requested_output_dir != configured_output_dir

    if is_iqs_mode() and override_requested and not args.force_override:
        print(
            "--output-dir override is refused in IQS_MODE=1 unless "
            "--force-override is supplied.",
            file=sys.stderr,
        )
        return 2

    log_path = _configure_logging()
    result = prune_outputs(
        args.output_dir,
        retention_days=args.retention_days,
        dry_run=args.dry_run,
    )
    logging.info("Retention run complete: %s", result)

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            "Retention complete: "
            f"scanned={result['scanned']} pruned={result['pruned']} "
            f"skipped={result['skipped']} errors={result['errors']} "
            f"log={log_path}"
        )
    return 1 if result["errors"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
