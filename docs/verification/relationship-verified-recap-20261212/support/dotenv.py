"""Minimal .env loader for this verification run when python-dotenv is unavailable."""

import os
from pathlib import Path


def load_dotenv(dotenv_path=None, override=False):
    if dotenv_path is None:
        return False
    path = Path(dotenv_path)
    if not path.is_file():
        return False
    loaded = False
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if key and (override or key not in os.environ):
            os.environ[key] = value
            loaded = True
    return loaded
