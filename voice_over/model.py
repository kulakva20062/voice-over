"""Autonomous model download, validation, and offline loading for Silero TTS."""

from __future__ import annotations

import contextlib
import http.client
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

DEFAULT_MODEL_NAME = "v5_ru"
DEFAULT_SPEAKER = "xenia"
FEMALE_SPEAKERS: tuple[str, ...] = ("xenia", "kseniya", "baya")
ALL_SPEAKERS: tuple[str, ...] = ("xenia", "kseniya", "baya", "aidar", "eugene")
VALID_SAMPLE_RATES: tuple[int, ...] = (8000, 24000, 48000)

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "v5_ru": {
        "filename": "v5_ru.pt",
        "url": "https://models.silero.ai/models/tts/ru/v5_ru.pt",
    },
    "v5_6_ru": {
        "filename": "v5_6_ru.pt",
        "url": "https://models.silero.ai/models/tts/ru/v5_6_ru.pt",
    },
    "v4_ru": {
        "filename": "v4_ru.pt",
        "url": "https://models.silero.ai/models/tts/ru/v4_ru.pt",
    },
}

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")
_USER_AGENT = "voice-over-tts/0.1.0"
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}


def _get_path_lock(dest_path: Path) -> threading.Lock:
    resolved = dest_path.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[resolved] = lock
        return lock


@contextlib.contextmanager
def _download_lock(dest_path: Path) -> Iterator[None]:
    """Serialize concurrent downloads of the same target across threads and processes."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dest_path.with_name(f".{dest_path.name}.lock")
    thread_lock = _get_path_lock(dest_path)
    with thread_lock:
        if fcntl is None:
            yield
            return
        with open(lock_path, "a+b") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


class ModelError(RuntimeError):
    """Base error for TTS model operations."""


class ModelNotFoundError(ModelError):
    """Raised when the model file is missing in offline mode."""


class ModelDownloadError(ModelError):
    """Raised when downloading or validating the model fails."""


def get_default_model_dir() -> Path:
    """Return the isolated local directory where voice-over stores its own models.

    Never reads from external caches such as ~/.cache/torch or ~/.cache/huggingface.
    """
    env_dir = os.environ.get("VOICE_OVER_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    project_root = Path(__file__).resolve().parent.parent
    is_source_checkout = (
        (project_root / "pyproject.toml").is_file()
        or (project_root / "voice-over.py").is_file()
    )
    if is_source_checkout:
        candidate = project_root / "models"
        if candidate.exists():
            if os.access(candidate, os.W_OK):
                return candidate
        elif os.access(project_root, os.W_OK):
            return candidate

    xdg_data = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    return (base / "voice-over" / "models").resolve()


def get_model_spec(model_name: str) -> dict[str, str]:
    """Look up download URL and filename for a known Silero model."""
    if model_name not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY)
        raise ValueError(f"Unknown model {model_name!r}. Supported: {supported}")
    return MODEL_REGISTRY[model_name]


def validate_model_file(path: Path, *, check_crc: bool = False) -> bool:
    """Verify that `path` is a non-empty, intact torch.package Silero TTS archive."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size == 0:
            return False
        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if not any(name.endswith("tts_models/model") for name in names):
                return False
            if check_crc and zf.testzip() is not None:
                return False
            return True
    except (OSError, zipfile.BadZipFile):
        return False


def _format_size(num_bytes: int) -> str:
    mb = num_bytes / (1024 * 1024)
    return f"{mb:.1f} MB"


def _write_progress(
    stream: TextIO,
    downloaded: int,
    total: int | None,
    *,
    final: bool = False,
) -> None:
    if total and total > 0:
        pct = min(100.0, (downloaded * 100.0) / total)
        msg = f"\rDownloading model: {_format_size(downloaded)} / {_format_size(total)} ({pct:5.1f}%)"
    else:
        msg = f"\rDownloading model: {_format_size(downloaded)}"
    stream.write(msg + ("\n" if final else ""))
    stream.flush()


def download_model(
    url: str,
    dest_path: Path,
    *,
    force: bool = False,
    retries: int = 5,
    timeout: float = 30.0,
    chunk_size: int = 256 * 1024,
    backoff_base: float = 1.5,
    progress: bool = True,
    progress_stream: TextIO | None = None,
) -> Path:
    """Download a Silero model file atomically with resume and retry support."""
    dest_path = Path(dest_path)
    if dest_path.is_dir():
        raise ModelDownloadError(f"Model destination path is a directory: {dest_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    out_stream = progress_stream if progress_stream is not None else sys.stderr

    with _download_lock(dest_path):
        if dest_path.exists() and not force:
            if validate_model_file(dest_path):
                return dest_path
            # Corrupt existing target — replace it.
            dest_path.unlink(missing_ok=True)

        part_path = dest_path.with_name(dest_path.name + ".part")
        if force and part_path.exists():
            part_path.unlink(missing_ok=True)

        last_error: Exception | None = None
        max_attempts = max(1, retries)
        attempt = 0
        reset_416_used = False

        while attempt < max_attempts:
            attempt += 1
            existing_size = part_path.stat().st_size if part_path.exists() else 0
            headers = {"User-Agent": _USER_AGENT}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"

            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = getattr(resp, "status", 200)
                    expected_total: int | None = None

                    if status == 206:
                        content_range = resp.headers.get("Content-Range", "")
                        match = _CONTENT_RANGE_RE.match(content_range)
                        if match:
                            range_start = int(match.group(1))
                            total_str = match.group(3)
                            if range_start == existing_size:
                                mode = "ab"
                            elif range_start == 0:
                                existing_size = 0
                                mode = "wb"
                            else:
                                part_path.unlink(missing_ok=True)
                                raise ModelDownloadError(
                                    f"Server returned mismatched Content-Range start "
                                    f"{range_start} (expected {existing_size})"
                                )
                            if total_str != "*":
                                expected_total = int(total_str)
                        else:
                            if existing_size > 0:
                                part_path.unlink(missing_ok=True)
                                raise ModelDownloadError(
                                    f"Server returned HTTP 206 without valid Content-Range: {content_range!r}"
                                )
                            mode = "wb"
                            cl = resp.headers.get("Content-Length")
                            if cl and cl.isdigit():
                                expected_total = int(cl)
                    else:
                        # Server returned full content (200) — restart cleanly.
                        existing_size = 0
                        mode = "wb"
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            expected_total = int(cl)

                    downloaded = existing_size
                    last_report = 0.0
                    with open(part_path, mode) as fh:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if progress:
                                now = time.monotonic()
                                if now - last_report >= 0.2:
                                    _write_progress(out_stream, downloaded, expected_total)
                                    last_report = now

                    if progress:
                        _write_progress(out_stream, downloaded, expected_total, final=True)

                    if expected_total is not None and downloaded != expected_total:
                        raise ModelDownloadError(
                            f"Incomplete download: got {downloaded} bytes, expected {expected_total}"
                        )

                    if not validate_model_file(part_path, check_crc=True):
                        part_path.unlink(missing_ok=True)
                        raise ModelDownloadError(
                            f"Downloaded file from {url} is not a valid Silero TTS torch.package archive"
                        )

                    os.replace(part_path, dest_path)
                    return dest_path

            except urllib.error.HTTPError as exc:
                code = exc.code
                reason = exc.reason
                exc.close()
                if code == 416 and part_path.exists():
                    # Partial file may already be complete or out-of-range.
                    if validate_model_file(part_path, check_crc=True):
                        os.replace(part_path, dest_path)
                        return dest_path
                    part_path.unlink(missing_ok=True)
                    if not reset_416_used:
                        reset_416_used = True
                        attempt -= 1
                        continue
                    last_error = exc
                elif 400 <= code < 500 and code not in (408, 429):
                    raise ModelDownloadError(f"HTTP {code} downloading {url}: {reason}") from exc
                else:
                    last_error = exc
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                ConnectionError,
                OSError,
                ModelDownloadError,
            ) as exc:
                last_error = exc

            if attempt < max_attempts:
                delay = backoff_base ** (attempt - 1)
                if progress:
                    out_stream.write(
                        f"\nDownload attempt {attempt}/{max_attempts} failed ({last_error}); "
                        f"retrying in {delay:.1f}s...\n"
                    )
                    out_stream.flush()
                time.sleep(delay)

        raise ModelDownloadError(
            f"Failed to download model from {url} after {max_attempts} attempts: {last_error}"
        ) from last_error


def ensure_model(
    model_name: str = DEFAULT_MODEL_NAME,
    model_dir: Path | str | None = None,
    *,
    offline: bool = False,
    force_download: bool = False,
    progress: bool = True,
    progress_stream: TextIO | None = None,
    url_override: str | None = None,
) -> Path:
    """Ensure the requested Silero TTS model exists locally in voice-over's isolated directory."""
    spec = get_model_spec(model_name)
    target_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else get_default_model_dir()
    dest_path = target_dir / spec["filename"]

    if not force_download and validate_model_file(dest_path):
        return dest_path

    if offline:
        raise ModelNotFoundError(
            f"Model '{model_name}' not found at {dest_path} and offline mode is enabled. "
            f"Run once without --offline (or with --download-only) to download it."
        )

    url = url_override or spec["url"]
    return download_model(
        url,
        dest_path,
        force=force_download,
        progress=progress,
        progress_stream=progress_stream,
    )


def resolve_device(device: str = "auto") -> str:
    """Resolve torch device name ('cpu' or 'cuda')."""
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ModelError("CUDA device requested, but torch.cuda.is_available() is False")
        return "cuda"
    if device == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device {device!r}. Choose 'auto', 'cpu', or 'cuda'.")


def load_model(model_path: Path | str, device: str = "auto") -> tuple[Any, str]:
    """Load a Silero TTS model completely offline from a local .pt torch.package file."""
    import torch

    path = Path(model_path)
    if not validate_model_file(path):
        raise ModelNotFoundError(f"Model file is missing or invalid: {path}")

    resolved_device = resolve_device(device)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        warnings.filterwarnings(
            "ignore",
            message=r".*TypedStorage is deprecated.*",
            category=UserWarning,
        )
        importer = torch.package.PackageImporter(str(path))
        model = importer.load_pickle("tts_models", "model")

    model.to(torch.device(resolved_device))
    return model, resolved_device
