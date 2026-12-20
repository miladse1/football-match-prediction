"""Content-addressed image tag for the Lambda build context.

The tag is a hash of exactly the files the Dockerfile copies (see serverless/.dockerignore),
so the same code and model always get the same tag and a changed file always gets a new
one. That suits an ECR repository with immutable tags: an existing tag is reused instead
of rebuilt, and the smoke test can prove which local files a deployed image came from.

    python serverless/cloud/context_tag.py          # prints e.g. ctx-3f2a9c0d81b4
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

SERVERLESS_DIR = Path(__file__).resolve().parents[1]
CONTEXT_FILES = ("Dockerfile", ".dockerignore", "requirements.txt", "build/model.json")
CONTEXT_DIRS = ("football_inference",)


def context_files(root: Path = SERVERLESS_DIR) -> list[Path]:
    files = [root / name for name in CONTEXT_FILES]
    for directory in CONTEXT_DIRS:
        files += sorted(p for p in (root / directory).rglob("*.py") if "__pycache__" not in p.parts)
    missing = [str(p.relative_to(root)) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"build context incomplete, missing: {missing}")
    return files


def context_tag(root: Path = SERVERLESS_DIR) -> str:
    digest = hashlib.sha256()
    for path in context_files(root):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return "ctx-" + digest.hexdigest()[:12]


if __name__ == "__main__":
    try:
        print(context_tag())
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
