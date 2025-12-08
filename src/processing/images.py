"""Lightweight helpers for handling uploaded or sample images."""
from __future__ import annotations

import base64
import re
import urllib.parse
from typing import Optional


def decode_data_uri(data_uri: str) -> Optional[bytes]:
    if not data_uri:
        return None

    if "," in data_uri:
        try:
            header, encoded = data_uri.split(",", 1)
        except ValueError:
            return None
    else:
        encoded = data_uri

    is_base64 = "base64" in header if "," in data_uri else False
    if is_base64:
        try:
            return base64.b64decode(encoded)
        except (ValueError, base64.binascii.Error):
            return None

    try:
        return urllib.parse.unquote_to_bytes(encoded)
    except Exception:
        return None


def normalize_data_uri(content: str) -> Optional[str]:
    if not content:
        return None
    if content.startswith("data:"):
        return content
    # Assume raw base64 PNG otherwise
    if re.fullmatch(r"[A-Za-z0-9+/=]+", content.strip()):
        return f"data:image/png;base64,{content.strip()}"
    return None
