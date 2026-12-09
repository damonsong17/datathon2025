"""Generate the team's challenge-format CSV from an evaluation archive."""

import argparse
from pathlib import Path

from onboarding.cli import main as onboarding_main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("evaluation.zip"),
        help="evaluation archive or directory of client records (default: evaluation.zip)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("DesparatelyDeepSeek.csv"),
        help="prediction CSV path (default: DesparatelyDeepSeek.csv)",
    )
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"evaluation input not found: {args.input}. Supply the challenge archive with --input.")

    onboarding_main(["predict", "--input", str(args.input), "--out", str(args.out)])


if __name__ == "__main__":
    main()
