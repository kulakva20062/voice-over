"""Unit tests for audio conversion, WAV/file writing, stdout streaming, and playback."""

from __future__ import annotations

import gc
import io
import sys
import tempfile
import threading
import unittest
import warnings
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from voice_over.audio import (
    AudioError,
    AudioPlaybackError,
    SUPPORTED_PLAYERS,
    apply_fade,
    build_player_command,
    find_audio_player,
    float_to_pcm16,
    silence_pcm16,
    stream_to_player,
    write_audio_file,
    write_stream_stdout,
)


class _BrokenPipeStream:
    def write(self, data: bytes) -> int:
        raise BrokenPipeError("pipe closed")

    def flush(self) -> None:
        pass


class TestAudioPrimitives(unittest.TestCase):
    def test_float_to_pcm16_clamps_and_sanitizes(self) -> None:
        arr = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, np.nan, np.inf, -np.inf], dtype=np.float32)
        pcm = float_to_pcm16(arr)
        samples = np.frombuffer(pcm, dtype="<i2")
        self.assertEqual(samples.tolist(), [-32767, -32767, 0, 32767, 32767, 0, 32767, -32767])
        self.assertEqual(float_to_pcm16(np.array([], dtype=np.float32)), b"")

    def test_apply_fade(self) -> None:
        ones = np.ones(4800, dtype=np.float32)
        faded = apply_fade(ones, 48000, fade_ms=5.0)
        self.assertAlmostEqual(float(faded[0]), 0.0, places=5)
        self.assertAlmostEqual(float(faded[-1]), 0.0, places=5)
        self.assertAlmostEqual(float(faded[len(faded) // 2]), 1.0, places=5)
        # Edge case: empty and tiny
        self.assertEqual(apply_fade(np.array([]), 48000).size, 0)
        self.assertEqual(apply_fade(np.array([0.5]), 48000).tolist(), [0.5])

    def test_silence_pcm16(self) -> None:
        s = silence_pcm16(0.1, 48000)
        self.assertEqual(len(s), 4800 * 2)
        self.assertEqual(set(s), {0})
        self.assertEqual(silence_pcm16(0.0, 48000), b"")


class TestAudioOutputs(unittest.TestCase):
    def test_write_audio_file_wav_and_atomic_cleanup(self) -> None:
        chunks = [silence_pcm16(0.05, 48000), float_to_pcm16(np.full(2400, 0.25, dtype=np.float32))]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "out.wav"
            saved = write_audio_file(out, chunks, 48000)
            self.assertEqual(saved, out)
            self.assertTrue(out.is_file())
            with wave.open(str(out), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), 48000)
                self.assertEqual(wf.getnframes(), 4800)

            # Atomic cleanup if chunk generator raises mid-stream
            def failing_chunks():
                yield chunks[0]
                raise RuntimeError("boom")

            bad_out = Path(tmp) / "should_not_exist.wav"
            with self.assertRaises(RuntimeError):
                write_audio_file(bad_out, failing_chunks(), 48000)
            self.assertFalse(bad_out.exists())
            leftovers = list(Path(tmp).glob(".voice-over_*"))
            self.assertEqual(leftovers, [])

    def test_write_audio_file_flac(self) -> None:
        try:
            import soundfile  # noqa: F401
        except ImportError:
            self.skipTest("soundfile not installed")

        chunk = float_to_pcm16(np.linspace(-0.5, 0.5, 4800, dtype=np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.flac"
            write_audio_file(out, [chunk], 48000)
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 0)

    def test_write_stream_stdout_wav_and_pcm(self) -> None:
        chunk1 = silence_pcm16(0.02, 24000)
        chunk2 = float_to_pcm16(np.full(480, 0.5, dtype=np.float32))

        wav_buf = io.BytesIO()
        written_wav = write_stream_stdout([chunk1, chunk2], 24000, stream_format="wav", stream=wav_buf)
        self.assertEqual(written_wav, len(wav_buf.getvalue()))
        self.assertTrue(wav_buf.getvalue().startswith(b"RIFF"))
        with wave.open(io.BytesIO(wav_buf.getvalue()), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 960)

        pcm_buf = io.BytesIO()
        written_pcm = write_stream_stdout([chunk1, chunk2], 24000, stream_format="pcm", stream=pcm_buf)
        self.assertEqual(written_pcm, len(chunk1) + len(chunk2))
        self.assertEqual(pcm_buf.getvalue(), chunk1 + chunk2)

        # BrokenPipeError should be swallowed cleanly
        self.assertEqual(
            write_stream_stdout([chunk1], 24000, stream_format="pcm", stream=_BrokenPipeStream()),  # type: ignore[arg-type]
            0,
        )

    def test_player_commands_and_error_handling(self) -> None:
        for player in SUPPORTED_PLAYERS:
            cmd = build_player_command(player, 48000)
            self.assertEqual(cmd[0], player)

        with self.assertRaises(ValueError):
            build_player_command("unknown_player", 48000)

        with mock.patch("voice_over.audio.shutil.which", return_value=None):
            with self.assertRaises(AudioPlaybackError):
                find_audio_player("auto", 48000)

        # Test real streaming of 0.05s silence through auto-selected player if available
        try:
            player_name, _ = find_audio_player("auto", 48000)
        except AudioPlaybackError:
            self.skipTest("No audio player available in PATH")

        used = stream_to_player([silence_pcm16(0.05, 48000)], 48000, player="auto")
        self.assertEqual(used, player_name)

    def test_write_audio_file_rejects_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AudioError):
                write_audio_file(tmp, [silence_pcm16(0.01, 48000)], 48000)

    def test_stream_to_player_drains_heavy_stderr_without_deadlock(self) -> None:
        noisy_script = (
            "import sys\n"
            "sys.stderr.write('W' * 200000)\n"
            "sys.stderr.flush()\n"
            "sys.stdin.buffer.read()\n"
        )
        done = threading.Event()
        err_holder: list[BaseException] = []

        def _run() -> None:
            try:
                chunks = [b"\x00" * 32768 for _ in range(8)]
                with mock.patch(
                    "voice_over.audio.find_audio_player",
                    return_value=("noisy", [sys.executable, "-c", noisy_script]),
                ):
                    stream_to_player(chunks, 48000)
            except BaseException as exc:  # pragma: no cover
                err_holder.append(exc)
            finally:
                done.set()

        th = threading.Thread(target=_run, daemon=True)
        th.start()
        self.assertTrue(done.wait(timeout=5.0), "stream_to_player deadlocked on heavy stderr output")
        self.assertEqual(err_holder, [])

    def test_stream_to_player_cleans_up_subprocess_on_midstream_error(self) -> None:
        def failing_gen():
            yield b"\x00\x00" * 100
            raise RuntimeError("mid-stream boom")

        with mock.patch(
            "voice_over.audio.find_audio_player",
            return_value=("pycat", [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                with self.assertRaises(RuntimeError):
                    stream_to_player(failing_gen(), 48000)
                gc.collect()
            self.assertEqual([str(w.message) for w in caught], [])


if __name__ == "__main__":
    unittest.main()
