#!/usr/bin/env python3
"""
scripts/check_drift.py
----------------------
CLI tool to check for model drift using PSI (Population Stability Index).

Usage:
    python scripts/check_drift.py --baseline models/baseline.json --predictions predictions.json
    python scripts/check_drift.py --baseline models/baseline.json --predictions predictions.json --json

Exit codes:
    0 = green  (PSI < 0.1, no significant drift)
    1 = yellow (0.1 <= PSI < 0.2, moderate drift)
    2 = red    (PSI >= 0.2, significant drift)
    3 = unavailable (invalid inputs or no observations)
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.monitoring import DriftMonitor
from config.categories import VALID_CATEGORIES


def load_predictions(path: Path) -> list:
    """Load predictions from JSON file."""
    with open(path, "r") as f:
        data = json.load(f)

    # Support both {"predictions": [...]} and plain [...]
    if isinstance(data, dict):
        data = data.get("predictions")
    if isinstance(data, list):
        return data
    raise ValueError("Invalid predictions format")


def main():
    """Run drift check."""
    parser = argparse.ArgumentParser(
        description="Check for model drift using PSI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exit codes:
  0 = green  (no significant drift)
  1 = yellow (moderate drift - investigate)
  2 = red    (significant drift - investigate)
  3 = unavailable (invalid inputs or no observations)

Examples:
  %(prog)s --baseline models/baseline.json --predictions recent_predictions.json
  %(prog)s --baseline baseline.json --predictions preds.json --json
        """,
    )

    parser.add_argument(
        "--baseline",
        required=True,
        help="Path to baseline distribution JSON file",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to predictions JSON file",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Optional assertion of the manifest's exact label order",
    )
    parser.add_argument(
        "--yellow-threshold",
        type=float,
        default=0.1,
        help="PSI threshold for yellow/warning status (default: 0.1)",
    )
    parser.add_argument(
        "--red-threshold",
        type=float,
        default=0.2,
        help="PSI threshold for red/critical status (default: 0.2)",
    )

    args = parser.parse_args()

    try:
        monitor = DriftMonitor(
            args.categories or VALID_CATEGORIES,
            args.yellow_threshold,
            args.red_threshold,
        )
        monitor.record_predictions(load_predictions(Path(args.predictions)))
        report = monitor.report_for(args.baseline)
    except (OSError, UnicodeError, json.JSONDecodeError):
        report = {
            "status": "unavailable",
            "message": "Cannot read baseline or predictions",
        }
    except ValueError as exc:
        report = {"status": "unavailable", "message": str(exc)}

    # Output results
    if args.json:
        print(json.dumps(report, indent=2))
    elif report["status"] == "unavailable":
        print(f"Drift unavailable: {report['message']}", file=sys.stderr)
    else:
        status = report["status"].upper()
        psi = report["psi"]
        message = report["message"]
        n_preds = report["n_predictions"]

        status_colors = {"GREEN": "OK", "YELLOW": "WARNING", "RED": "CRITICAL"}
        status_label = status_colors.get(status, status)

        print(f"Drift Status: [{status_label}] {status}")
        print(f"PSI Value:    {psi:.4f}")
        print(f"Predictions:  {n_preds}")
        print(f"Message:      {message}")

    # Exit with status code
    exit_codes = {"green": 0, "yellow": 1, "red": 2}
    sys.exit(exit_codes.get(report["status"], 3))


if __name__ == "__main__":
    main()
