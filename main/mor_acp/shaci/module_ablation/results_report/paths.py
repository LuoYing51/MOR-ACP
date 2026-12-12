"""Support the long result paths used by this Windows project."""
from __future__ import annotations
import os
from pathlib import Path


def absolute_path(value):
    path = Path(value).expanduser().resolve()
    text = str(path)
    if os.name == "nt" and not text.startswith("\\\\?\\"):
        text = "\\\\?\\UNC\\" + text[2:] if text.startswith("\\\\") else "\\\\?\\" + text
        path = Path(text)
    return path
