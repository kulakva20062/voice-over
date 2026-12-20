"""End-to-end integration tests with the real Silero v5_ru model and CLI."""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
import warnings
import wave
from pathlib import Path

import numpy as np

from voice_over.cli import main as cli_main
from voice_over.model import (
    DEFAULT_MODEL_NAME,
    get_default_model_dir,
    get_model_spec,
    load_model,
    validate_model_file,
)
from voice_over.synthesizer import Synthesizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_DIR = get_default_model_dir()
LOCAL_MODEL_PATH = LOCAL_MODEL_DIR / get_model_spec(DEFAULT_MODEL_NAME)["filename"]


def _wav_rms(wav_bytes_or_path: bytes | Path) -> tuple[int, int, float]:
    """Return `(sample_rate, num_frames, rms_amplitude)` for a WAV file or bytes."""
    src = io.BytesIO(wav_bytes_or_path) if isinstance(wav_bytes_or_path, bytes) else str(wav_bytes_or_path)
    with wave.open(src, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    return rate, nframes, rms


@unittest.skipUnless(
    validate_model_file(LOCAL_MODEL_PATH),
    f"Local Silero model not found at {LOCAL_MODEL_PATH}",
)
class TestSynthesizerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.synth = Synthesizer(
            model_dir=LOCAL_MODEL_DIR,
            speaker="xenia",
            sample_rate=48000,
            offline=True,
            progress=False,
        )
        cls.synth.ensure_loaded()

    def test_load_model_emits_no_warnings(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model, device = load_model(LOCAL_MODEL_PATH)
        self.assertIsNotNone(model)
        self.assertIn(device, ("cpu", "cuda"))
        self.assertEqual(
            [(w.category.__name__, str(w.message)) for w in caught],
            [],
            f"Unexpected warnings during load_model: {caught}",
        )

    def test_synthesize_to_file_female_xenia(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hello.wav"
            saved = self.synth.synthesize_to_file(
                "Привет! Сегодня 20 декабря 2026 года, температура -5°C, а версия Python 3.14.",
                out,
            )
            self.assertEqual(saved, out)
            rate, nframes, rms = _wav_rms(out)
            self.assertEqual(rate, 48000)
            self.assertGreater(nframes, 48000)  # > 1 second of speech
            self.assertGreater(rms, 0.01)  # genuine non-silent audio

    def test_synthesize_long_text_chunking(self) -> None:
        paragraph = (
            "Это длинный абзац для проверки автоматического разбиения текста "
            "на фрагменты, чтобы модель никогда не превышала лимит длины. "
        )
        long_text = (paragraph * 8) + "\n\n" + (paragraph * 8)
        self.assertGreater(len(long_text), 1800)

        chunks = list(self.synth.synthesize_chunks(long_text, max_chars=500))
        self.assertGreaterEqual(len(chunks), 4)
        total_pcm = b"".join(chunks)
        self.assertGreater(len(total_pcm), 48000 * 2 * 10)  # > 10 seconds

    def test_synthesize_kseniya_24khz_and_ssml(self) -> None:
        synth24 = Synthesizer(
            model_dir=LOCAL_MODEL_DIR,
            speaker="kseniya",
            sample_rate=24000,
            offline=True,
            progress=False,
        )
        pcm = synth24.synthesize_pcm("<speak>Привет! <break time='200ms'/> Всё работает.</speak>", ssml=True)
        self.assertGreater(len(pcm), 24000)

    def test_long_ssml_chunking_including_tail_text(self) -> None:
        # Long SSML with plain text, <p> tags, and <break/> tags with trailing tail text
        long_ssml_tail = (
            "<speak>"
            + " ".join(
                f"Предложение номер {i}: проверка <break time='100ms'/> текста после тега."
                for i in range(25)
            )
            + "</speak>"
        )
        self.assertGreater(len(long_ssml_tail), 1200)
        pcm = self.synth.synthesize_pcm(long_ssml_tail, ssml=True)
        self.assertGreater(len(pcm), 48000 * 2 * 5)

    def test_long_ssml_plain_text_around_break_tag(self) -> None:
        # Long plain-text runs (>1000 chars) before and after a single <break/> tag
        long_lead = (
            "<speak>"
            + ("Это длинный фрагмент обычного текста перед паузой. " * 22)
            + "<break time='150ms'/>Конец."
            + "</speak>"
        )
        long_tail = (
            "<speak>Начало.<break time='150ms'/>"
            + ("Это длинный фрагмент обычного текста после паузы. " * 22)
            + "</speak>"
        )
        self.assertGreater(len(long_lead), 1000)
        self.assertGreater(len(long_tail), 1000)
        self.assertGreater(len(self.synth.synthesize_pcm(long_lead, ssml=True)), 48000 * 2 * 5)
        self.assertGreater(len(self.synth.synthesize_pcm(long_tail, ssml=True)), 48000 * 2 * 5)

    def test_synthesize_on_cpu_device(self) -> None:
        synth_cpu = Synthesizer(
            model_dir=LOCAL_MODEL_DIR,
            speaker="xenia",
            sample_rate=48000,
            device="cpu",
            offline=True,
            progress=False,
        )
        pcm = synth_cpu.synthesize_pcm("Проверка синтеза речи на процессоре.")
        self.assertEqual(synth_cpu.resolved_device, "cpu")
        self.assertGreater(len(pcm), 48000)

    def test_invalid_and_indivisible_ssml_rejected_eagerly(self) -> None:
        with self.assertRaises(ValueError):
            self.synth.synthesize_pcm("<speak>Привет <broken>", ssml=True)
        with self.assertRaises(ValueError):
            self.synth.synthesize_pcm("<speak><break time='200ms'/></speak>", ssml=True)
        huge_single_tag = "<speak><p>" + ("Слово " * 200) + "</p></speak>"
        with self.assertRaises(ValueError):
            self.synth.synthesize_pcm(huge_single_tag, ssml=True)

    def test_eager_validation_on_empty_or_unspeakable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "must_not_exist.wav"
            for bad in ("", "   ", "...", "😀🔥"):
                with self.assertRaises(ValueError):
                    self.synth.synthesize_to_file(bad, out)
                self.assertFalse(out.exists())


class TestCLIIntegration(unittest.TestCase):
    def test_cli_flag_validation_and_error_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_utf8 = tmp_path / "binary.bin"
            bad_utf8.write_bytes(b"\xff\xfe\x00\x80")
            cases = [
                # Conflicting mode and output
                ["--mode", "stream", "-o", str(tmp_path / "x.wav"), "Привет"],
                # Conflicting stdout and mode file
                ["--stdout", "--mode", "file", "Привет"],
                # Conflicting -o - and --stream-to player
                ["-o", "-", "--stream-to", "player", "Привет"],
                # Conflicting offline and force-download
                ["--offline", "--force-download", "--download-only"],
                # Conflicting positional text and --input
                ["-i", str(tmp_path / "in.txt"), "Привет"],
                # Missing input file
                ["-i", str(tmp_path / "missing.txt"), "--mode", "file", "-o", str(tmp_path / "out.wav")],
                # Input path is a directory
                ["-i", str(tmp_path), "--mode", "file", "-o", str(tmp_path / "out.wav")],
                # Input file is not valid UTF-8
                ["-i", str(bad_utf8), "--mode", "file", "-o", str(tmp_path / "out.wav")],
                # Output path is a directory
                ["--offline", "--model-dir", str(LOCAL_MODEL_DIR), "--mode", "file", "-o", str(tmp_path), "Привет"],
                # Malformed SSML
                ["--offline", "--model-dir", str(LOCAL_MODEL_DIR), "--mode", "file", "-o", str(tmp_path / "out.wav"), "--ssml", "<speak>Привет <broken>"],
                # Offline mode with empty model-dir
                ["--offline", "--model-dir", str(tmp_path / "empty_models"), "--mode", "file", "Привет"],
                # Punctuation-only text
                ["--offline", "--model-dir", str(LOCAL_MODEL_DIR), "--mode", "file", "-o", str(tmp_path / "out.wav"), "..."],
            ]
            for argv in cases:
                err = io.StringIO()
                rc = cli_main(argv, stdin=io.StringIO(""), stderr=err)
                self.assertEqual(rc, 1, f"Expected rc=1 for {argv}, got {rc}, stderr={err.getvalue()}")
                self.assertIn("Ошибка:", err.getvalue())

    @unittest.skipUnless(
        validate_model_file(LOCAL_MODEL_PATH),
        f"Local Silero model not found at {LOCAL_MODEL_PATH}",
    )
    def test_cli_subprocess_file_and_stream_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. --download-only with existing local model
            dl = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "voice-over.py"), "--offline", "--download-only"],
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(dl.returncode, 0, dl.stderr.decode("utf-8", "replace"))
            self.assertEqual(dl.stdout, b"")

            # 2. --mode file -o out.wav via stdin
            out_wav = tmp_path / "stdin_out.wav"
            r_file = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "voice-over.py"),
                    "--offline",
                    "--mode",
                    "file",
                    "-o",
                    str(out_wav),
                ],
                input="Привет из стандартного ввода! Зам+ок открыт.".encode("utf-8"),
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(r_file.returncode, 0, r_file.stderr.decode("utf-8", "replace"))
            self.assertNotIn(b"Warning", r_file.stderr)
            self.assertEqual(r_file.stdout, b"")
            rate, nframes, rms = _wav_rms(out_wav)
            self.assertEqual(rate, 48000)
            self.assertGreater(nframes, 24000)
            self.assertGreater(rms, 0.01)

            # 3. --mode stream --stream-to stdout (WAV format) via -i FILE
            in_txt = tmp_path / "input.txt"
            in_txt.write_text("Проверка потокового вывода в формате вав.", encoding="utf-8")
            r_wav = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "voice-over.py"),
                    "--offline",
                    "--mode",
                    "stream",
                    "--stream-to",
                    "stdout",
                    "-i",
                    str(in_txt),
                ],
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(r_wav.returncode, 0, r_wav.stderr.decode("utf-8", "replace"))
            self.assertNotIn(b"Warning", r_wav.stderr)
            self.assertTrue(r_wav.stdout.startswith(b"RIFF"))
            rate_s, nframes_s, rms_s = _wav_rms(r_wav.stdout)
            self.assertEqual(rate_s, 48000)
            self.assertGreater(nframes_s, 24000)
            self.assertGreater(rms_s, 0.01)

            # 4. --mode stream --stream-to stdout --stream-format pcm (raw s16le PCM)
            r_pcm = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "voice-over.py"),
                    "--offline",
                    "--mode",
                    "stream",
                    "--stream-to",
                    "stdout",
                    "--stream-format",
                    "pcm",
                    "Проверка сырого потока.",
                ],
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(r_pcm.returncode, 0, r_pcm.stderr.decode("utf-8", "replace"))
            self.assertNotIn(b"Warning", r_pcm.stderr)
            self.assertFalse(r_pcm.stdout.startswith(b"RIFF"))
            self.assertGreater(len(r_pcm.stdout), 48000)
            self.assertEqual(len(r_pcm.stdout) % 2, 0)


if __name__ == "__main__":
    unittest.main()
