"""High-level autonomous Russian TTS synthesizer built on Silero v5."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, TextIO
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

from .audio import (
    AudioError,
    apply_fade,
    float_to_pcm16,
    silence_pcm16,
    stream_to_player,
    write_audio_file,
    write_stream_stdout,
)
from .model import (
    ALL_SPEAKERS,
    DEFAULT_MODEL_NAME,
    DEFAULT_SPEAKER,
    VALID_SAMPLE_RATES,
    ModelError,
    ensure_model,
    load_model,
)
from .normalize import chunk_text, has_speakable_text, normalize_text

_SILERO_SSML_HARD_LIMIT = 950


def _split_ssml(stripped: str, max_chars: int) -> list[tuple[str, float]]:
    """Validate SSML XML and split oversized SSML into Silero-safe <speak> chunks."""
    try:
        root = ET.fromstring(stripped)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid SSML XML: {exc}") from exc

    if root.tag != "speak":
        raise ValueError(f"SSML root element must be <speak>, got <{root.tag}>.")

    inner_text = "".join(root.itertext())
    if not has_speakable_text(inner_text):
        raise ValueError("SSML input contains no speakable Cyrillic text.")

    limit = min(max_chars, _SILERO_SSML_HARD_LIMIT)
    if len(stripped) <= limit:
        return [(stripped, 0.0)]

    wrapper_overhead = len("<speak></speak>")
    inner_limit = max(20, limit - wrapper_overhead)

    # Case 1: plain text inside <speak>...</speak> with no child elements
    if len(root) == 0:
        plain = (root.text or "").strip()
        subchunks = chunk_text(plain, max_chars=inner_limit)
        if not subchunks:
            raise ValueError("SSML input produced no speakable chunks.")
        return [(f"<speak>{xml_escape(piece)}</speak>", pause) for piece, pause in subchunks]

    # Case 2: split along top-level children and text segments of <speak>
    def _append_plain_fragments(raw_text: str | None) -> None:
        if not raw_text or not raw_text.strip():
            return
        plain = raw_text.strip()
        escaped = xml_escape(plain)
        if len(escaped) <= inner_limit:
            fragments.append(escaped)
            return
        # Split oversized plain text runs inside <speak> while respecting XML escaping length.
        sub_limit = inner_limit
        while True:
            subchunks = chunk_text(plain, max_chars=sub_limit)
            if not subchunks:
                return
            escaped_pieces = [xml_escape(piece) for piece, _ in subchunks]
            if all(len(p) <= inner_limit for p in escaped_pieces) or sub_limit <= 20:
                fragments.extend(escaped_pieces)
                return
            sub_limit = max(20, sub_limit // 2)

    fragments: list[str] = []
    _append_plain_fragments(root.text)
    for child in root:
        tail = child.tail
        child.tail = None
        frag = ET.tostring(child, encoding="unicode")
        fragments.append(frag)
        _append_plain_fragments(tail)

    grouped: list[str] = []
    current = ""
    for frag in fragments:
        if len(frag) + wrapper_overhead > _SILERO_SSML_HARD_LIMIT:
            raise ValueError(
                "SSML fragment exceeds Silero's 1000-character limit; "
                "split long text into smaller <p> or <s> elements."
            )
        if not current:
            current = frag
        elif len(current) + 1 + len(frag) + wrapper_overhead <= limit:
            current = f"{current} {frag}"
        else:
            grouped.append(current)
            current = frag
    if current:
        grouped.append(current)

    result: list[tuple[str, float]] = []
    for idx, body in enumerate(grouped):
        wrapped = f"<speak>{body}</speak>"
        if has_speakable_text("".join(ET.fromstring(wrapped).itertext())):
            pause = 0.0 if idx == len(grouped) - 1 else 0.15
            result.append((wrapped, pause))
    if not result:
        raise ValueError("SSML input produced no speakable chunks.")
    if result:
        last_chunk, _ = result[-1]
        result[-1] = (last_chunk, 0.0)
    return result


class Synthesizer:
    """Autonomous Russian text-to-speech synthesizer with female Silero voices."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        model_dir: Path | str | None = None,
        speaker: str = DEFAULT_SPEAKER,
        sample_rate: int = 48000,
        device: str = "auto",
        offline: bool = False,
        force_download: bool = False,
        progress: bool = True,
        progress_stream: TextIO | None = None,
        url_override: str | None = None,
    ) -> None:
        if speaker not in ALL_SPEAKERS:
            raise ValueError(
                f"Unknown speaker {speaker!r}. Available: {', '.join(ALL_SPEAKERS)}"
            )
        if sample_rate not in VALID_SAMPLE_RATES:
            rates = ", ".join(str(r) for r in VALID_SAMPLE_RATES)
            raise ValueError(f"Unsupported sample_rate {sample_rate}. Available: {rates}")

        self.model_name = model_name
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.speaker = speaker
        self.sample_rate = sample_rate
        self.device = device
        self.offline = offline
        self.force_download = force_download
        self.progress = progress
        self.progress_stream = progress_stream
        self.url_override = url_override

        self._model: Any = None
        self._model_path: Path | None = None
        self._resolved_device: str | None = None

    @property
    def model_path(self) -> Path | None:
        return self._model_path

    @property
    def resolved_device(self) -> str | None:
        return self._resolved_device

    def ensure_loaded(self) -> Path:
        """Download (if needed) and load the Silero TTS model into memory."""
        if self._model is not None and self._model_path is not None:
            return self._model_path

        path = ensure_model(
            model_name=self.model_name,
            model_dir=self.model_dir,
            offline=self.offline,
            force_download=self.force_download,
            progress=self.progress,
            progress_stream=self.progress_stream,
            url_override=self.url_override,
        )
        model, resolved_device = load_model(path, device=self.device)
        self._model = model
        self._model_path = path
        self._resolved_device = resolved_device
        return path

    def _prepare_chunks(
        self,
        text: str,
        *,
        normalize: bool,
        ssml: bool,
        max_chars: int,
    ) -> list[tuple[str, float]]:
        if not text or not text.strip():
            raise ValueError("Input text is empty.")

        if ssml:
            stripped = text.strip()
            if not stripped.startswith("<speak"):
                stripped = f"<speak>{stripped}</speak>"
            return _split_ssml(stripped, max_chars=max_chars)

        processed = normalize_text(text) if normalize else text.strip()
        if not has_speakable_text(processed):
            detail = " after normalization" if normalize else ""
            raise ValueError(
                f"Input text contains no speakable Cyrillic text{detail}."
            )

        chunks = chunk_text(processed, max_chars=max_chars)
        if not chunks:
            raise ValueError("Input text produced no speakable chunks.")
        return chunks

    def _synthesize_single_chunk(self, chunk: str, *, ssml: bool) -> bytes:
        import torch

        try:
            with torch.no_grad():
                if ssml:
                    audio = self._model.apply_tts(
                        ssml_text=chunk,
                        speaker=self.speaker,
                        sample_rate=self.sample_rate,
                    )
                else:
                    audio = self._model.apply_tts(
                        text=chunk,
                        speaker=self.speaker,
                        sample_rate=self.sample_rate,
                    )
        except ValueError:
            raise
        except Exception as exc:
            raise ModelError(f"Silero TTS synthesis failed: {exc}") from exc

        if hasattr(audio, "detach"):
            arr = audio.detach().cpu().numpy()
        else:
            arr = audio
        faded = apply_fade(arr, self.sample_rate, fade_ms=5.0)
        return float_to_pcm16(faded)

    def synthesize_chunks(
        self,
        text: str,
        *,
        normalize: bool = True,
        ssml: bool = False,
        max_chars: int = 700,
    ) -> Iterator[bytes]:
        """Validate input eagerly and yield 16-bit LE mono PCM chunks as synthesized."""
        chunks = self._prepare_chunks(
            text,
            normalize=normalize,
            ssml=ssml,
            max_chars=max_chars,
        )
        self.ensure_loaded()

        def _generate() -> Iterator[bytes]:
            for piece, pause_sec in chunks:
                pcm = self._synthesize_single_chunk(piece, ssml=ssml)
                if pcm:
                    yield pcm
                if pause_sec > 0:
                    pause_bytes = silence_pcm16(pause_sec, self.sample_rate)
                    if pause_bytes:
                        yield pause_bytes

        return _generate()

    def synthesize_pcm(
        self,
        text: str,
        *,
        normalize: bool = True,
        ssml: bool = False,
        max_chars: int = 700,
    ) -> bytes:
        """Synthesize text and return raw 16-bit LE mono PCM bytes."""
        return b"".join(
            self.synthesize_chunks(
                text,
                normalize=normalize,
                ssml=ssml,
                max_chars=max_chars,
            )
        )

    def synthesize_to_file(
        self,
        text: str,
        output_path: Path | str,
        *,
        normalize: bool = True,
        ssml: bool = False,
        max_chars: int = 700,
    ) -> Path:
        """Synthesize text and save the resulting audio to `output_path`."""
        out_path = Path(output_path)
        if out_path.exists() and out_path.is_dir():
            raise AudioError(f"Output path is a directory: {out_path}")

        chunks = self.synthesize_chunks(
            text,
            normalize=normalize,
            ssml=ssml,
            max_chars=max_chars,
        )
        return write_audio_file(out_path, chunks, self.sample_rate)

    def synthesize_to_stream(
        self,
        text: str,
        *,
        target: str = "player",
        stream_format: str = "wav",
        player: str = "auto",
        stdout_stream: BinaryIO | None = None,
        normalize: bool = True,
        ssml: bool = False,
        max_chars: int = 700,
    ) -> str | int:
        """Synthesize text into an audio stream (real-time playback or stdout)."""
        if target not in ("player", "stdout"):
            raise ValueError(f"Unsupported stream target {target!r}. Choose 'player' or 'stdout'.")

        chunks = self.synthesize_chunks(
            text,
            normalize=normalize,
            ssml=ssml,
            max_chars=max_chars,
        )
        if target == "stdout":
            return write_stream_stdout(
                chunks,
                self.sample_rate,
                stream_format=stream_format,
                stream=stdout_stream,
            )
        return stream_to_player(chunks, self.sample_rate, player=player)
