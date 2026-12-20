"""Unit tests for autonomous model downloading, validation, and offline loading."""

from __future__ import annotations

import http.server
import io
import os
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from voice_over.model import (
    DEFAULT_MODEL_NAME,
    MODEL_REGISTRY,
    ModelDownloadError,
    ModelNotFoundError,
    download_model,
    ensure_model,
    get_default_model_dir,
    get_model_spec,
    validate_model_file,
)


def _make_fake_model_bytes(payload_size: int = 32 * 1024) -> bytes:
    """Create a valid ZIP file mimicking Silero's torch.package archive structure."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("ru_test/tts_models/model", b"M" * payload_size)
        zf.writestr("ru_test/.data/0.storage", b"S" * 1024)
    return buf.getvalue()


class _ModelHTTPServer:
    """Local HTTP test server supporting Range resume and fault injection."""

    def __init__(
        self,
        payload: bytes,
        *,
        fail_first_n: int = 0,
        fail_status: int = 503,
        ignore_range: bool = False,
    ) -> None:
        self.payload = payload
        self.fail_first_n = fail_first_n
        self.fail_status = fail_status
        self.ignore_range = ignore_range
        self.request_count = 0
        self.range_headers: list[str | None] = []

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                outer.request_count += 1
                rng = self.headers.get("Range")
                outer.range_headers.append(rng)

                if outer.request_count <= outer.fail_first_n:
                    self.send_response(outer.fail_status)
                    self.end_headers()
                    return

                data = outer.payload
                if rng and not outer.ignore_range and rng.startswith("bytes="):
                    start_str = rng.removeprefix("bytes=").split("-", 1)[0]
                    start = int(start_str)
                    if start >= len(data):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.end_headers()
                        return
                    chunk = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, fmt: str, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v5_ru.pt"

    def __enter__(self) -> _ModelHTTPServer:
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class TestModelManagement(unittest.TestCase):
    def test_default_model_and_registry(self) -> None:
        self.assertEqual(DEFAULT_MODEL_NAME, "v5_ru")
        for name in ("v5_ru", "v5_6_ru", "v4_ru"):
            self.assertIn(name, MODEL_REGISTRY)
            spec = get_model_spec(name)
            self.assertEqual(spec["filename"], f"{name}.pt")
            self.assertTrue(spec["url"].startswith("https://models.silero.ai/"))

        with self.assertRaises(ValueError):
            get_model_spec("nonexistent_model")

    def test_validate_model_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            valid = tmp_path / "valid.pt"
            valid.write_bytes(_make_fake_model_bytes())
            self.assertTrue(validate_model_file(valid))

            empty = tmp_path / "empty.pt"
            empty.write_bytes(b"")
            self.assertFalse(validate_model_file(empty))

            garbage = tmp_path / "garbage.pt"
            garbage.write_bytes(b"not a zip file")
            self.assertFalse(validate_model_file(garbage))

            wrong_zip = tmp_path / "wrong.pt"
            with zipfile.ZipFile(wrong_zip, "w") as zf:
                zf.writestr("something_else.txt", "hello")
            self.assertFalse(validate_model_file(wrong_zip))

            self.assertFalse(validate_model_file(tmp_path / "missing.pt"))

    def test_fresh_download_and_offline_reuse(self) -> None:
        payload = _make_fake_model_bytes()
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(payload) as srv:
            model_dir = Path(tmp) / "isolated_models"
            stderr_buf = io.StringIO()

            # Offline mode must fail when not yet downloaded
            with self.assertRaises(ModelNotFoundError):
                ensure_model("v5_ru", model_dir=model_dir, offline=True)
            self.assertEqual(srv.request_count, 0)

            # First run downloads autonomously into isolated directory
            path = ensure_model(
                "v5_ru",
                model_dir=model_dir,
                progress=True,
                progress_stream=stderr_buf,
                url_override=srv.url,
            )
            self.assertEqual(path, model_dir / "v5_ru.pt")
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(srv.request_count, 1)
            self.assertIn("Downloading model", stderr_buf.getvalue())

            # Subsequent run (even without offline flag) makes ZERO network calls
            path2 = ensure_model(
                "v5_ru",
                model_dir=model_dir,
                progress=False,
                url_override=srv.url,
            )
            self.assertEqual(path2, path)
            self.assertEqual(srv.request_count, 1)

            # Strict offline mode succeeds with local file
            path3 = ensure_model("v5_ru", model_dir=model_dir, offline=True)
            self.assertEqual(path3, path)
            self.assertEqual(srv.request_count, 1)

    def test_resume_from_partial_download(self) -> None:
        payload = _make_fake_model_bytes(payload_size=64 * 1024)
        split = len(payload) // 3
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(payload) as srv:
            dest = Path(tmp) / "v5_ru.pt"
            part = Path(tmp) / "v5_ru.pt.part"
            part.write_bytes(payload[:split])

            download_model(srv.url, dest, progress=False)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertFalse(part.exists())
            self.assertEqual(srv.range_headers, [f"bytes={split}-"])

    def test_resume_fallback_when_server_ignores_range(self) -> None:
        payload = _make_fake_model_bytes()
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(payload, ignore_range=True) as srv:
            dest = Path(tmp) / "v5_ru.pt"
            part = Path(tmp) / "v5_ru.pt.part"
            part.write_bytes(payload[:100])

            download_model(srv.url, dest, progress=False)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertFalse(part.exists())

    def test_retries_on_transient_server_error(self) -> None:
        payload = _make_fake_model_bytes()
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(payload, fail_first_n=2) as srv:
            dest = Path(tmp) / "v5_ru.pt"
            download_model(srv.url, dest, retries=4, backoff_base=1.01, progress=False)
            self.assertEqual(srv.request_count, 3)
            self.assertEqual(dest.read_bytes(), payload)

    def test_corrupted_download_is_rejected_and_cleaned_up(self) -> None:
        corrupt_payload = b"definitely not a valid torch package zip"
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(corrupt_payload) as srv:
            dest = Path(tmp) / "v5_ru.pt"
            with self.assertRaises(ModelDownloadError):
                download_model(srv.url, dest, retries=1, progress=False)
            self.assertFalse(dest.exists())
            self.assertFalse((Path(tmp) / "v5_ru.pt.part").exists())

    def test_env_model_dir_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"VOICE_OVER_MODEL_DIR": tmp}):
                self.assertEqual(get_default_model_dir(), Path(tmp).resolve())

    def test_installed_site_packages_does_not_pollute_site_packages(self) -> None:
        import voice_over.model as model_mod

        with tempfile.TemporaryDirectory() as tmp:
            fake_sp_file = Path(tmp) / "venv" / "lib" / "python3.12" / "site-packages" / "voice_over" / "model.py"
            fake_sp_file.parent.mkdir(parents=True)
            fake_sp_file.touch()
            xdg_tmp = Path(tmp) / "xdg_data"
            with mock.patch.object(model_mod, "__file__", str(fake_sp_file)):
                with mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(xdg_tmp)}, clear=False):
                    prev = os.environ.pop("VOICE_OVER_MODEL_DIR", None)
                    try:
                        resolved = get_default_model_dir()
                    finally:
                        if prev is not None:
                            os.environ["VOICE_OVER_MODEL_DIR"] = prev
            self.assertNotIn("site-packages", str(resolved))
            self.assertEqual(resolved, (xdg_tmp / "voice-over" / "models").resolve())

    def test_concurrent_downloads_serialize_to_single_request(self) -> None:
        payload = _make_fake_model_bytes(payload_size=128 * 1024)
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(payload) as srv:
            dest = Path(tmp) / "v5_ru.pt"
            errors: list[Exception] = []

            def worker() -> None:
                try:
                    download_model(srv.url, dest, progress=False, chunk_size=2048)
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=10)

            self.assertEqual(errors, [])
            self.assertEqual(srv.request_count, 1)
            self.assertEqual(dest.read_bytes(), payload)

    def test_crc_corruption_is_detected_and_rejected(self) -> None:
        payload = bytearray(_make_fake_model_bytes(payload_size=16 * 1024))
        # Flip a byte inside the stored payload to corrupt ZIP CRC while preserving headers
        mid = len(payload) // 2
        payload[mid] ^= 0xFF
        corrupt_zip = bytes(payload)

        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(corrupt_zip) as srv:
            raw_path = Path(tmp) / "bad_crc.pt"
            raw_path.write_bytes(corrupt_zip)
            self.assertFalse(validate_model_file(raw_path, check_crc=True))

            dest = Path(tmp) / "v5_ru.pt"
            with self.assertRaises(ModelDownloadError):
                download_model(srv.url, dest, retries=1, progress=False)
            self.assertFalse(dest.exists())
            self.assertFalse((Path(tmp) / "v5_ru.pt.part").exists())

    def test_stale_oversized_part_recovers_on_416_with_single_retry(self) -> None:
        payload = _make_fake_model_bytes(payload_size=32 * 1024)
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(payload) as srv:
            dest = Path(tmp) / "v5_ru.pt"
            part = Path(tmp) / "v5_ru.pt.part"
            part.write_bytes(b"X" * (len(payload) + 128))

            download_model(srv.url, dest, retries=1, progress=False)
            self.assertEqual(dest.read_bytes(), payload)
            self.assertFalse(part.exists())

    def test_retries_on_http_429_rate_limit(self) -> None:
        payload = _make_fake_model_bytes()
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(
            payload, fail_first_n=1, fail_status=429
        ) as srv:
            dest = Path(tmp) / "v5_ru.pt"
            download_model(srv.url, dest, retries=3, backoff_base=1.01, progress=False)
            self.assertEqual(srv.request_count, 2)
            self.assertEqual(dest.read_bytes(), payload)

    def test_download_rejects_directory_destination_before_network(self) -> None:
        payload = _make_fake_model_bytes()
        with tempfile.TemporaryDirectory() as tmp, _ModelHTTPServer(payload) as srv:
            dest_dir = Path(tmp) / "v5_ru.pt"
            dest_dir.mkdir()
            with self.assertRaises(ModelDownloadError):
                download_model(srv.url, dest_dir, force=True, retries=1, progress=False)
            self.assertEqual(srv.request_count, 0)


if __name__ == "__main__":
    unittest.main()
