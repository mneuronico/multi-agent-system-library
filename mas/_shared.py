from __future__ import annotations
# mas.py

import os
import json
import sqlite3
import traceback
import uuid
import threading
from typing import Optional, List, Dict, Callable, Any, Union
import pickle
import importlib.util
import asyncio
try:
    from telegram import Update
    from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
    from telegram.request import HTTPXRequest
except ImportError:
    Update = None
    Application = None
    CommandHandler = None
    MessageHandler = None
    filters = None
    HTTPXRequest = None

    class ContextTypes:
        DEFAULT_TYPE = object

import re
import tempfile
import requests
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        raise ImportError("python-dotenv is required to load .env files: pip install python-dotenv")
try:
    from dotenv import dotenv_values
except ImportError:
    def dotenv_values(*args, **kwargs):
        raise ImportError("python-dotenv is required to load .env files: pip install python-dotenv")
import inspect
from datetime import datetime, timezone, timedelta
import mimetypes, shutil
from importlib import resources
import logging
import base64
import hashlib
import hmac
import collections
import textwrap
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
try:
    from flask import Flask, request, jsonify
except ImportError:
    Flask = None
    request = None
    jsonify = None
import copy
import subprocess
import abc
import wave
import zlib

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:
    from backports.zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_h)


def decode_history_content(content: Any) -> Any:
    """Turn a message_history.content value back into text.

    With history_compression on, MAS stores the content compressed with zlib, as a BLOB (bytes);
    rows written without it are text. Anything reading history files directly (dashboards, stats
    scripts) can pass every content value through this function.
    """
    if isinstance(content, memoryview):
        content = content.tobytes()
    if isinstance(content, (bytes, bytearray)):
        return zlib.decompress(bytes(content)).decode("utf-8")
    return content



def what(file: Union[str, bytes, None] = None, h: Optional[bytes] = None) -> Optional[str]:
    data = None

    # imghdr.what supports either a file path/obj or a header bytes blob via h=
    if h is not None:
        data = h
    elif file is not None:
        try:
            if hasattr(file, "read"):
                data = file.read(32)
            elif isinstance(file, (bytes, bytearray)):
                data = bytes(file)
            else:
                with open(file, "rb") as f:
                    data = f.read(32)
        except Exception:
            return None
    else:
        return None

    # JPEG
    if data.startswith(b"\xFF\xD8\xFF"):
        return "jpeg"
    # PNG
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    # GIF
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    # BMP
    if data.startswith(b"BM"):
        return "bmp"
    # TIFF (little/big endian)
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    # WebP (RIFF....WEBP)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    # HEIC/HEIF / AVIF ('ftyp' brand)
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"heis", b"mif1", b"msf1"):
            return "heic"
        if brand in (b"avif", b"avis"):
            return "avif"

    return None

def safe_path_component(value: Any) -> str:
    """A user or chat id as one file name / S3 key component: kept when plain, encoded otherwise.

    The history, the files folder and maws's S3 keys all name a user's data with it, so they agree.
    """
    raw = str(value)
    if raw and raw not in {".", ".."} and ".." not in raw and re.fullmatch(r"[A-Za-z0-9_.-]+", raw):
        return raw
    encoded = base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii").rstrip("=")
    return f"u_{encoded or 'empty'}"


def is_path_inside(root: Any, path: Any) -> bool:
    """True when ``path`` resolves (symlinks and ``..`` included) to something strictly inside ``root``."""
    try:
        real_root = os.path.normcase(os.path.realpath(root))
        target = os.path.normcase(os.path.realpath(path))
        return target != real_root and os.path.commonpath([real_root, target]) == real_root
    except (TypeError, ValueError, OSError):
        # For example a path on another Windows drive.
        return False


def get_readme(owner: str, repo: str, branch: str = None,
               token: str = None) -> str:
    url = f"https://api.github.com/repos/{owner}/{repo}/readme"
    if branch:
        url += f"?ref={branch}"

    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"

    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return base64.b64decode(data["content"]).decode("utf-8")

