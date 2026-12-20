"""voice-over — autonomous Russian text-to-speech mini-utility using Silero TTS."""

from .audio import (
    AudioError,
    AudioPlaybackError,
    float_to_pcm16,
    pcm16_to_wav_bytes,
    stream_to_player,
    write_audio_file,
    write_stream_stdout,
)
from .model import (
    ALL_SPEAKERS,
    DEFAULT_MODEL_NAME,
    DEFAULT_SPEAKER,
    FEMALE_SPEAKERS,
    ModelDownloadError,
    ModelError,
    ModelNotFoundError,
    ensure_model,
    get_default_model_dir,
)
from .normalize import chunk_text, has_speakable_text, int_to_russian, normalize_text
from .synthesizer import Synthesizer

__all__ = [
    "ALL_SPEAKERS",
    "AudioError",
    "AudioPlaybackError",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_SPEAKER",
    "FEMALE_SPEAKERS",
    "ModelDownloadError",
    "ModelError",
    "ModelNotFoundError",
    "Synthesizer",
    "chunk_text",
    "ensure_model",
    "float_to_pcm16",
    "get_default_model_dir",
    "has_speakable_text",
    "int_to_russian",
    "normalize_text",
    "pcm16_to_wav_bytes",
    "stream_to_player",
    "write_audio_file",
    "write_stream_stdout",
]
