"""Check Python source files against target (400) and hard (500) line-count limits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TARGET_LIMIT = 400
HARD_LIMIT = 500
REPO_ROOT = Path(__file__).resolve().parents[1]


def count_lines(path: Path) -> int:
    """Count lines matching `wc -l` semantics via splitlines()."""
    return len(path.read_text(encoding="utf-8").splitlines())


def check_directory(root: Path) -> int:
    """Audit all Python files under `root` and return process exit code."""
    if not root.exists():
        print(f"ERROR: Target directory does not exist: {root}", file=sys.stderr)
        return 1
    if not root.is_dir():
        print(f"ERROR: Target path is not a directory: {root}", file=sys.stderr)
        return 1

    py_files = sorted(p for p in root.rglob("*.py") if p.is_file())
    warnings: list[tuple[int, Path]] = []
    failures: list[tuple[int, Path]] = []
    max_lines = 0

    for path in py_files:
        n_lines = count_lines(path)
        if n_lines > max_lines:
            max_lines = n_lines
        if n_lines > HARD_LIMIT:
            failures.append((n_lines, path))
        elif n_lines > TARGET_LIMIT:
            warnings.append((n_lines, path))

    def fmt_path(p: Path) -> str:
        try:
            return str(p.relative_to(REPO_ROOT))
        except ValueError:
            return str(p)

    for n_lines, path in sorted(warnings, key=lambda item: (-item[0], str(item[1]))):
        print(f"WARN  {n_lines:>4} lines (> {TARGET_LIMIT} target): {fmt_path(path)}")

    for n_lines, path in sorted(failures, key=lambda item: (-item[0], str(item[1]))):
        print(f"FAIL  {n_lines:>4} lines (> {HARD_LIMIT} limit):  {fmt_path(path)}")

    print(
        f"Checked {len(py_files)} Python files under {fmt_path(root)} "
        f"(max: {max_lines} lines, warnings: {len(warnings)}, failures: {len(failures)})."
    )
    return 1 if failures else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=f"Enforce a {HARD_LIMIT}-line hard ceiling (warn > {TARGET_LIMIT}) on Python files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Directory to scan recursively for *.py files (defaults to <repo_root>/src).",
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=None,
        help="Optional positional directory to scan (alternative to --root).",
    )
    args = parser.parse_args(argv)
    if args.root is not None and args.directory is not None:
        parser.error("Specify either --root or a positional directory, not both.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = args.root or args.directory or (REPO_ROOT / "src")
    return check_directory(target)


if __name__ == "__main__":
    raise SystemExit(main())
