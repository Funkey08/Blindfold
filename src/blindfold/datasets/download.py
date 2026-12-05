"""Download a file once, verify its SHA-256, and only then move it into place."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

USER_AGENT = "blindfold (+https://github.com/Funkey08/Blindfold)"


def download(url: str, sha256: str, target: Path | str) -> Path:
    """Fetch `url` to `target`. A failed or mismatched download leaves no file behind.

    A User-Agent is sent because some hosts (Harvard Dataverse) refuse Python's default.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    handle, name = tempfile.mkstemp(dir=target.parent, suffix=".part")
    partial = Path(name)
    try:
        with os.fdopen(handle, "wb") as out, urllib.request.urlopen(request) as response:
            shutil.copyfileobj(response, out)
        digest = hashlib.sha256(partial.read_bytes()).hexdigest()
        if digest != sha256:
            raise ValueError(f"checksum mismatch for {url}: got {digest}, expected {sha256}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target
