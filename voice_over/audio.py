"""Audio conversion, file output, stdout streaming, and real-time playback."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from collections.abc import Iterable
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

SUPPORTED_PLAYERS: tuple[str, ...] = ("paplay", "play", "aplay", "pw-play", "ffplay")
SUPPORTED_STREAM_FORMATS: tuple[str, ...] = ("wav", "pcm")


class AudioError(RuntimeError):
    """Base error for audio encoding or output."""


class AudioPlaybackError(AudioError):
    """Raised when streaming audio to a system audio player fails."""


def apply_fade(audio: Any, sample_rate: int, fade_ms: float = 5.0) -> np.ndarray:
    """Apply short linear fade-in/fade-out to prevent boundary clicks."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0 or fade_ms <= 0:
        return arr

    fade_samples = min(int(sample_rate * fade_ms / 1000.0), arr.size // 2)
    if fade_samples <= 1:
        return arr

    out = arr.copy()
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def float_to_pcm16(audio: Any) -> bytes:
    """Convert floating-point audio samples in [-1, 1] to 16-bit signed LE PCM bytes."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2")
    return pcm.tobytes()


def silence_pcm16(duration_sec: float, sample_rate: int) -> bytes:
    """Return 16-bit mono PCM silence bytes for `duration_sec` seconds."""
    if duration_sec <= 0 or sample_rate <= 0:
        return b""
    num_samples = int(round(duration_sec * sample_rate))
    return b"\x00\x00" * num_samples


def pcm16_to_wav_bytes(pcm_data: bytes, sample_rate: int) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()


def write_audio_file(
    output_path: Path | str,
    pcm_chunks: Iterable[bytes],
    sample_rate: int,
) -> Path:
    """Write PCM16 mono chunks atomically to an audio file (.wav or soundfile formats)."""
    path = Path(output_path)
    if path.exists() and path.is_dir():
        raise AudioError(f"Output path is a directory: {path}")

    suffix = path.suffix.lower() or ".wav"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".voice-over_", suffix=suffix, dir=str(path.parent))
        os.close(fd)
    except OSError as exc:
        raise AudioError(f"Cannot create output file '{path}': {exc}") from exc

    tmp_path = Path(tmp_name)

    try:
        if suffix == ".wav":
            try:
                with wave.open(str(tmp_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sample_rate)
                    for chunk in pcm_chunks:
                        if chunk:
                            wf.writeframes(chunk)
            except OSError as exc:
                raise AudioError(f"Failed to write WAV file '{path}': {exc}") from exc
        else:
            try:
                import soundfile as sf
            except ImportError as exc:
                raise AudioError(
                    f"Format '{suffix}' requires the 'soundfile' package; "
                    f"use '.wav' or install soundfile."
                ) from exc

            raw = b"".join(chunk for chunk in pcm_chunks if chunk)
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
            try:
                sf.write(str(tmp_path), samples, sample_rate)
            except Exception as exc:
                raise AudioError(f"Failed to encode audio as '{suffix}': {exc}") from exc

        try:
            os.replace(tmp_path, path)
        except OSError as exc:
            raise AudioError(f"Failed to save audio file '{path}': {exc}") from exc
        return path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_stream_stdout(
    pcm_chunks: Iterable[bytes],
    sample_rate: int,
    *,
    stream_format: str = "wav",
    stream: BinaryIO | None = None,
) -> int:
    """Write audio stream to stdout (or provided binary stream) as WAV or raw PCM."""
    if stream_format not in SUPPORTED_STREAM_FORMATS:
        raise ValueError(
            f"Unsupported stream format {stream_format!r}. "
            f"Choose from: {', '.join(SUPPORTED_STREAM_FORMATS)}"
        )

    out = stream if stream is not None else sys.stdout.buffer
    written = 0

    try:
        if stream_format == "pcm":
            for chunk in pcm_chunks:
                if chunk:
                    out.write(chunk)
                    out.flush()
                    written += len(chunk)
        else:
            pcm_all = b"".join(chunk for chunk in pcm_chunks if chunk)
            wav_bytes = pcm16_to_wav_bytes(pcm_all, sample_rate)
            out.write(wav_bytes)
            out.flush()
            written = len(wav_bytes)
    except BrokenPipeError:
        return written

    return written


def build_player_command(player_name: str, sample_rate: int) -> list[str]:
    """Return command-line argv to stream raw 16-bit LE mono PCM to `player_name`."""
    if player_name == "paplay":
        return [
            "paplay",
            "--raw",
            f"--rate={sample_rate}",
            "--channels=1",
            "--format=s16le",
        ]
    if player_name == "play":
        return [
            "play",
            "-q",
            "-t",
            "raw",
            "-L",
            "-r",
            str(sample_rate),
            "-e",
            "signed",
            "-b",
            "16",
            "-c",
            "1",
            "-",
        ]
    if player_name == "aplay":
        return [
            "aplay",
            "-q",
            "-f",
            "S16_LE",
            "-r",
            str(sample_rate),
            "-c",
            "1",
            "-",
        ]
    if player_name == "pw-play":
        return [
            "pw-play",
            "--raw",
            "--rate",
            str(sample_rate),
            "--channels",
            "1",
            "--format",
            "s16",
            "-",
        ]
    if player_name == "ffplay":
        return [
            "ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ch_layout",
            "mono",
            "-i",
            "pipe:0",
        ]
    raise ValueError(
        f"Unsupported audio player {player_name!r}. "
        f"Supported: auto, {', '.join(SUPPORTED_PLAYERS)}"
    )


def find_audio_player(preferred: str = "auto", sample_rate: int = 48000) -> tuple[str, list[str]]:
    """Find an available CLI audio player and return `(name, argv)`."""
    if preferred != "auto":
        argv = build_player_command(preferred, sample_rate)
        if shutil.which(argv[0]) is None:
            raise AudioPlaybackError(
                f"Requested audio player '{preferred}' is not installed or not in PATH."
            )
        return preferred, argv

    for candidate in SUPPORTED_PLAYERS:
        if shutil.which(candidate) is not None:
            return candidate, build_player_command(candidate, sample_rate)

    raise AudioPlaybackError(
        "No supported audio player found in PATH "
        f"(checked: {', '.join(SUPPORTED_PLAYERS)}). "
        "Use --stream-to stdout or --mode file instead."
    )


def stream_to_player(
    pcm_chunks: Iterable[bytes],
    sample_rate: int,
    *,
    player: str = "auto",
) -> str:
    """Stream PCM16 mono chunks in real time to a system audio player."""
    player_name, argv = find_audio_player(preferred=player, sample_rate=sample_rate)

    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise AudioPlaybackError(f"Failed to start audio player '{player_name}': {exc}") from exc

    assert proc.stdin is not None
    assert proc.stderr is not None

    stderr_chunks: list[bytes] = []
    stderr_captured = 0
    max_stderr_capture = 64 * 1024

    def _drain_stderr() -> None:
        nonlocal stderr_captured
        assert proc.stderr is not None
        try:
            while True:
                data = proc.stderr.read(4096)
                if not data:
                    break
                if stderr_captured < max_stderr_capture:
                    take = min(len(data), max_stderr_capture - stderr_captured)
                    stderr_chunks.append(data[:take])
                    stderr_captured += take
        except OSError:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    try:
        for chunk in pcm_chunks:
            if not chunk:
                continue
            try:
                proc.stdin.write(chunk)
                proc.stdin.flush()
            except BrokenPipeError:
                break
        try:
            proc.stdin.close()
        except OSError:
            pass

        returncode = proc.wait()
    except BaseException:
        try:
            proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        raise
    finally:
        stderr_thread.join(timeout=2)
        try:
            proc.stderr.close()
        except OSError:
            pass

    stderr_bytes = b"".join(stderr_chunks)
    if returncode != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise AudioPlaybackError(
            f"Audio player '{player_name}' exited with code {returncode}"
            + (f": {err_msg}" if err_msg else "")
        )

    return player_name
