"""Run every lint and structure check; exit non-zero if any fails.

Usage: uv run python scripts/lint.py
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = ROOT / "vulture_allowlist.py"


def stale_allowlist() -> int:
    """Fail on allowlist names that vulture no longer reports for src/."""
    result = subprocess.run(
        ["vulture", "src"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    reported = set(re.findall(r"unused \w+ '(\w+)'", result.stdout))
    listed = set(re.findall(r"^_\.(\w+)", ALLOWLIST.read_text(encoding="utf-8"), re.MULTILINE))
    # `vulture src` without the allowlist reports every allowlisted name.
    stale = sorted(listed - reported)
    for name in stale:
        print(f"vulture_allowlist.py: '{name}' is no longer reported; remove the entry")
    return 1 if stale else 0


def run(command: list[str]) -> int:
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def main() -> int:
    steps = [
        ("ruff", lambda: run(["ruff", "check"])),
        ("import-linter", lambda: run(["lint-imports"])),
        ("vulture", lambda: run(["vulture"])),
        ("vulture allowlist", stale_allowlist),
        ("structure", lambda: run([sys.executable, "scripts/check_structure.py"])),
    ]
    failed = []
    for name, step in steps:
        print(f"== {name}", flush=True)
        if step() != 0:
            failed.append(name)
    print("FAILED: " + ", ".join(failed) if failed else "OK: all checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
