"""Keep identifying details out of the saved benchmark data.

Saved records never contain the account id, API id or host, ARNs or credentials.
Lambda request ids and log stream names are replaced by salted hashes: equal values
stay equal within a run, so joins and per-environment counts still work, but they
cannot be looked up in the account. The salt is random per run and never saved.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from pathlib import Path
from typing import Iterable

PATTERNS = (
    re.compile(r"arn:aws[a-z-]*:"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"[a-z0-9]{10}\.execute-api\.[a-z0-9-]+\.amazonaws\.com"),
    re.compile(r"\b\d{12}\.dkr\.ecr\."),
)


class Hasher:
    def __init__(self, salt: bytes | None = None):
        self._salt = salt if salt is not None else secrets.token_bytes(16)

    def __call__(self, value: str | None) -> str | None:
        if value is None:
            return None
        return hashlib.sha256(self._salt + value.encode()).hexdigest()[:16]


def leaks(text: str, forbidden: Iterable[str]) -> list[str]:
    found = [f"literal #{i}" for i, value in enumerate(forbidden) if value and value in text]
    found += [p.pattern for p in PATTERNS if p.search(text)]
    return found


def check_files(paths: Iterable[Path], forbidden: Iterable[str]) -> None:
    """Raise if any file contains a forbidden literal or an identifying pattern."""
    forbidden = [f for f in forbidden if f]
    problems = []
    for path in paths:
        hits = leaks(path.read_text(encoding="utf-8"), forbidden)
        if hits:
            problems.append(f"{path.name}: {', '.join(hits)}")
    if problems:
        raise RuntimeError("identifying data in benchmark output: " + "; ".join(problems))
