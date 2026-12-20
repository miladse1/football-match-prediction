"""Minimal AWS Signature Version 4 signing for HTTP API (execute-api) requests.

Standard library only, so the smoke test and the later benchmark client need no
botocore. Credentials come from ``aws configure export-credentials``, which works with
the temporary credentials ``aws login`` caches; nothing is written to disk.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import shutil
import subprocess
from dataclasses import dataclass
from urllib.parse import quote, urlsplit

ALGORITHM = "AWS4-HMAC-SHA256"


@dataclass(frozen=True)
class Credentials:
    access_key: str
    secret_key: str
    session_token: str | None = None
    expiration: str | None = None  # ISO-8601, as returned by export-credentials

    def __repr__(self) -> str:  # never leak secrets into logs or tracebacks
        return f"Credentials(access_key='{self.access_key[:4]}…', secret_key='***', session_token={'***' if self.session_token else None})"


def credentials_from_cli(profile: str) -> Credentials:
    """Temporary credentials for a CLI profile, via ``aws configure export-credentials``."""
    aws = shutil.which("aws")
    if aws is None:
        raise RuntimeError("AWS CLI v2 not found on PATH")
    result = subprocess.run(  # noqa: S603 - fixed argv, resolved executable
        [aws, "configure", "export-credentials", "--profile", profile, "--format", "process"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"could not get credentials for profile {profile!r}; run: aws login --profile {profile}\n{result.stderr.strip()}")
    data = json.loads(result.stdout)
    return Credentials(data["AccessKeyId"], data["SecretAccessKey"], data.get("SessionToken"), data.get("Expiration"))


def _hmac(key: bytes, message: str) -> bytes:
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _canonical_query(query: str) -> str:
    if not query:
        return ""
    pairs = []
    for part in query.split("&"):
        key, _, value = part.partition("=")
        pairs.append((quote(key, safe="-_.~"), quote(value, safe="-_.~")))
    return "&".join(f"{k}={v}" for k, v in sorted(pairs))


def sign(
    method: str,
    url: str,
    *,
    region: str,
    credentials: Credentials,
    service: str = "execute-api",
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    now: _dt.datetime | None = None,
) -> dict[str, str]:
    """Return the request headers including ``Authorization``. Every header passed in is signed."""
    parts = urlsplit(url)
    now = now or _dt.datetime.now(_dt.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")

    signed = {k.lower().strip(): " ".join(str(v).split()) for k, v in (headers or {}).items()}
    signed["host"] = parts.netloc
    signed["x-amz-date"] = amz_date
    if credentials.session_token:
        signed["x-amz-security-token"] = credentials.session_token
    names = sorted(signed)
    canonical_headers = "".join(f"{name}:{signed[name]}\n" for name in names)
    signed_headers = ";".join(names)

    # Non-S3 services encode each path segment twice; for unreserved characters that is a no-op.
    path = quote(quote(parts.path or "/", safe="/-_.~"), safe="/-_.~")
    canonical_request = "\n".join(
        [method.upper(), path, _canonical_query(parts.query), canonical_headers, signed_headers, hashlib.sha256(body).hexdigest()]
    )
    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join([ALGORITHM, amz_date, scope, hashlib.sha256(canonical_request.encode()).hexdigest()])

    key = _hmac(("AWS4" + credentials.secret_key).encode(), date_stamp)
    for part in (region, service, "aws4_request"):
        key = _hmac(key, part)
    signature = hmac.new(key, string_to_sign.encode(), hashlib.sha256).hexdigest()

    out = {name: signed[name] for name in names if name != "host"}
    out["authorization"] = f"{ALGORITHM} Credential={credentials.access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
    return out
