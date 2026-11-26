"""Offline source-release check; reports locations, never matched secret text.

This is a lightweight safeguard, not a guarantee that a repository is anonymous
or free of every possible secret. It checks tracked and unignored new files,
not Git history or binary PDF metadata. It never reads ignored .env files.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "credential-like token": re.compile(
        r"(?:sk-(?:or-v1-)?[A-Za-z0-9_-]{24,}|AIza[A-Za-z0-9_-]{25,}|gh[pousr]_[A-Za-z0-9]{25,})"
    ),
    "personal absolute path": re.compile(r"(?:[A-Za-z]:[\\/]Users[\\/]|/" r"Users/|/" r"home/)[^\s\"']+"),
    "private key header": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
DISALLOWED_SUFFIXES = {".pkl", ".pickle", ".sqlite", ".sqlite3", ".faiss", ".safetensors"}


def candidates() -> list[Path]:
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT
    )
    return sorted({ROOT / value.decode("utf-8") for value in output.split(b"\0") if value})


def audit() -> dict:
    findings = []
    checked, python_count = 0, 0
    for path in candidates():
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if path.name == ".env" or path.suffix in DISALLOWED_SUFFIXES:
            findings.append({"path": relative, "issue": "private/generated artifact in source release"})
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            continue
        checked += 1
        for name, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                findings.append({"path": relative, "line": text.count("\n", 0, match.start()) + 1, "issue": name})
        if path.suffix == ".py":
            python_count += 1
            try:
                ast.parse(text, filename=relative)
            except SyntaxError as exc:
                findings.append({"path": relative, "line": exc.lineno, "issue": "Python syntax error"})
    return {"text_files_checked": checked, "python_files_checked": python_count, "findings": findings}


if __name__ == "__main__":
    report = audit()
    print(json.dumps(report, indent=2))
    sys.exit(bool(report["findings"]))
