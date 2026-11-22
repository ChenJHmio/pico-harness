"""Preview/collect old orphan tool artifacts; active runtimes block collection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True, help="Pico Runtime state directory")
    parser.add_argument("--apply", action="store_true", help="Delete only items in the verified orphan plan")
    parser.add_argument("--min-age-days", type=float, default=7)
    parser.add_argument("--max-delete-mib", type=int)
    parser.add_argument(
        "--session-root", type=Path, action="append", default=[], help="Additional JSONL session directory"
    )
    args = parser.parse_args()
    # Also support running this repository utility before an editable install.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pico.agent.tools.output_store import ToolOutputStore

    store = ToolOutputStore(args.state.resolve(), maintenance_only=True)
    result = store.collect_garbage(
        dry_run=not args.apply,
        min_age_seconds=args.min_age_days * 86400,
        max_delete_bytes=None if args.max_delete_mib is None else args.max_delete_mib * 1024 * 1024,
        extra_session_roots=args.session_root,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if args.apply and result["blocked_by_active_runtime"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
