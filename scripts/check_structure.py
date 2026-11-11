"""Fail on files and functions over the size limits in structure-check.json.

An exception entry records the current size as a ceiling. The check also fails
on entries whose target is gone or no longer over the limit, so the list only
shrinks.
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCAN = ("src", "tests", "tools", "scripts", "run.py")


def python_files() -> list[Path]:
    files: list[Path] = []
    for name in SCAN:
        path = ROOT / name
        files.extend([path] if path.is_file() else sorted(path.rglob("*.py")))
    return files


def function_sizes(tree: ast.AST) -> dict[str, int]:
    sizes: dict[str, int] = {}

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                name = prefix + child.name
                if not isinstance(child, ast.ClassDef):
                    sizes[name] = child.end_lineno - child.lineno + 1
                visit(child, name + ".")
            else:
                visit(child, prefix)

    visit(tree, "")
    return sizes


def measure() -> dict[tuple[str, str, str], int]:
    """Map (path, rule, function) to its size for every file and function."""
    sizes: dict[tuple[str, str, str], int] = {}
    for file in python_files():
        rel = file.relative_to(ROOT).as_posix()
        source = file.read_text(encoding="utf-8")
        sizes[(rel, "file-lines", "")] = len(source.splitlines())
        for name, lines in function_sizes(ast.parse(source)).items():
            sizes[(rel, "function-lines", name)] = lines
    return sizes


def limit_for(config: dict, path: str, rule: str) -> int:
    limits = config["limits"]
    if rule == "function-lines":
        return limits["function_lines"]
    return limits["test_file_lines"] if path.startswith("tests/") else limits["file_lines"]


def check(config: dict, sizes: dict[tuple[str, str, str], int]) -> list[str]:
    errors: list[str] = []
    entries = {(e["path"], e["rule"], e.get("function", "")): e for e in config["exceptions"]}
    for key, entry in entries.items():
        label = " ".join(part for part in key if part)
        if key not in sizes:
            errors.append(f"{label}: exception entry targets nothing that exists; remove it")
        elif sizes[key] <= limit_for(config, key[0], key[1]):
            errors.append(f"{label}: now {sizes[key]} lines, within the limit; remove the entry")
        elif sizes[key] > entry["max"]:
            ceiling = entry["max"]
            errors.append(f"{label}: {sizes[key]} lines exceeds its recorded ceiling {ceiling}")
        elif not entry.get("reason"):
            errors.append(f"{label}: exception entry has no reason")
    for key, size in sizes.items():
        limit = limit_for(config, key[0], key[1])
        if size > limit and key not in entries:
            label = " ".join(part for part in key if part)
            errors.append(f"{label}: {size} lines exceeds {limit} with no exception entry")
    return errors


def main() -> int:
    config = json.loads((ROOT / "structure-check.json").read_text(encoding="utf-8"))
    errors = check(config, measure())
    for error in errors:
        print(error)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
