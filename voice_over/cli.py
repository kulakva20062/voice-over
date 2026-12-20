"""Command-line interface for the voice-over autonomous Russian TTS utility."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from .audio import AudioError, SUPPORTED_PLAYERS, SUPPORTED_STREAM_FORMATS
from .model import (
    ALL_SPEAKERS,
    DEFAULT_MODEL_NAME,
    DEFAULT_SPEAKER,
    MODEL_REGISTRY,
    VALID_SAMPLE_RATES,
    ModelError,
    ensure_model,
)
from .synthesizer import Synthesizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice-over",
        description=(
            "Автономная утилита озвучки русского текста приятным женским голосом "
            "(Silero TTS v5, по умолчанию голос xenia)."
        ),
    )

    parser.add_argument(
        "text",
        nargs="*",
        help="Текст для озвучки (если не указан, читается из --input или stdin).",
    )

    output_group = parser.add_argument_group("Режим вывода (файл или поток звука)")
    output_group.add_argument(
        "-m",
        "--mode",
        choices=("file", "stream"),
        default=None,
        help=(
            "Режим вывода: 'file' — сохранить в аудиофайл, "
            "'stream' — вывести в поток звука (по умолчанию 'file' при указании -o, иначе 'stream')."
        ),
    )
    output_group.add_argument(
        "-o",
        "--output",
        default=None,
        metavar="PATH",
        help=(
            "Путь к выходному файлу для --mode file (по умолчанию output.wav). "
            "Укажите '-' для потокового вывода аудио в stdout."
        ),
    )
    output_group.add_argument(
        "--stream-to",
        choices=("player", "stdout"),
        default=None,
        help=(
            "Куда направлять аудиопоток в режиме --mode stream: "
            "'player' — воспроизведение в системный поток звука (по умолчанию), "
            "'stdout' — бинарный аудиопоток в stdout."
        ),
    )
    output_group.add_argument(
        "--stdout",
        action="store_true",
        help="Сокращение для --mode stream --stream-to stdout.",
    )
    output_group.add_argument(
        "--stream-format",
        choices=SUPPORTED_STREAM_FORMATS,
        default="wav",
        help="Формат аудиопотока при выводе в stdout: 'wav' (по умолчанию) или 'pcm' (s16le mono).",
    )
    output_group.add_argument(
        "--player",
        choices=("auto", *SUPPORTED_PLAYERS),
        default="auto",
        help="Плеер для воспроизведения потока звука (по умолчанию auto).",
    )

    input_group = parser.add_argument_group("Ввод и параметры речи")
    input_group.add_argument(
        "-i",
        "--input",
        dest="input_file",
        default=None,
        metavar="FILE",
        help="Прочитать текст из файла UTF-8 ('-' для чтения из stdin).",
    )
    input_group.add_argument(
        "-s",
        "--speaker",
        choices=ALL_SPEAKERS,
        default=DEFAULT_SPEAKER,
        help=(
            f"Голос диктора (по умолчанию {DEFAULT_SPEAKER}; "
            "женские: xenia, kseniya, baya; мужские: aidar, eugene)."
        ),
    )
    input_group.add_argument(
        "-r",
        "--sample-rate",
        type=int,
        choices=VALID_SAMPLE_RATES,
        default=48000,
        help="Частота дискретизации в Гц (по умолчанию 48000).",
    )
    input_group.add_argument(
        "--ssml",
        action="store_true",
        help="Интерпретировать входной текст как SSML-разметку.",
    )
    input_group.add_argument(
        "--no-normalize",
        action="store_true",
        help="Отключить нормализацию чисел, символов и латиницы перед синтезом.",
    )

    model_group = parser.add_argument_group("Модель и автономная работа")
    model_group.add_argument(
        "--model",
        choices=tuple(MODEL_REGISTRY.keys()),
        default=DEFAULT_MODEL_NAME,
        help=f"Версия модели Silero TTS (по умолчанию {DEFAULT_MODEL_NAME}).",
    )
    model_group.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Собственная директория хранения скачанной модели "
            "(по умолчанию ./models или переменная VOICE_OVER_MODEL_DIR)."
        ),
    )
    model_group.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Устройство инференса: auto, cpu или cuda (по умолчанию auto).",
    )
    model_group.add_argument(
        "--offline",
        action="store_true",
        help="Строгий автономный режим: не обращаться к сети, ошибка если модель не скачана.",
    )
    model_group.add_argument(
        "--download-only",
        action="store_true",
        help="Только скачать модель в локальную директорию и выйти.",
    )
    model_group.add_argument(
        "--force-download",
        action="store_true",
        help="Принудительно скачать модель заново.",
    )
    model_group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Отключить информационные сообщения и прогресс загрузки в stderr.",
    )

    return parser


def _resolve_output_mode(args: argparse.Namespace) -> tuple[str, Path | None, str]:
    """Return `(mode, output_path, stream_to)` after validating flag combinations."""
    mode = args.mode
    output = args.output
    stream_to = args.stream_to

    if args.stdout:
        if mode == "file":
            raise ValueError("Флаг --stdout несовместим с --mode file.")
        if stream_to == "player":
            raise ValueError("Флаг --stdout несовместим с --stream-to player.")
        mode = "stream"
        stream_to = "stdout"

    if output == "-":
        if mode == "file":
            raise ValueError("Для вывода в stdout используйте --mode stream --stream-to stdout (или без --mode file).")
        if stream_to == "player":
            raise ValueError("Флаг -o - несовместим с --stream-to player.")
        mode = "stream"
        stream_to = "stdout"
        output = None

    if mode is None:
        if output is not None:
            mode = "file"
        else:
            mode = "stream"

    if mode == "file":
        if stream_to is not None:
            raise ValueError("Флаг --stream-to используется только с --mode stream.")
        output_path = Path(output) if output is not None else Path("output.wav")
        return "file", output_path, "player"

    # mode == "stream"
    if output is not None:
        raise ValueError(
            f"Флаг --output ({output}) несовместим с --mode stream. "
            "Используйте --mode file для записи в файл или --stream-to stdout / -o - для потока в stdout."
        )
    resolved_stream_to = stream_to or "player"
    return "stream", None, resolved_stream_to


def _read_input_text(args: argparse.Namespace, stdin: TextIO) -> str:
    if args.text and args.input_file is not None:
        raise ValueError("Нельзя одновременно указывать позиционный текст и --input.")

    if args.input_file is not None:
        if args.input_file == "-":
            return stdin.read()
        in_path = Path(args.input_file)
        if in_path.is_dir():
            raise ValueError(f"Входной путь является директорией, а не файлом: {in_path}")
        if not in_path.is_file():
            raise FileNotFoundError(f"Входной файл не найден: {in_path}")
        try:
            return in_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Не удалось прочитать файл '{in_path}' в кодировке UTF-8: {exc}") from exc

    if args.text:
        return " ".join(args.text)

    if not stdin.isatty():
        return stdin.read()

    raise ValueError(
        "Не передан текст для озвучки. Передайте текст аргументом, через --input FILE или через stdin."
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    in_stream = stdin if stdin is not None else sys.stdin
    err_stream = stderr if stderr is not None else sys.stderr

    def log(msg: str) -> None:
        if not args.quiet:
            err_stream.write(msg + "\n")
            err_stream.flush()

    try:
        if args.download_only:
            if args.offline and args.force_download:
                raise ValueError("Нельзя одновременно использовать --offline и --force-download.")
            path = ensure_model(
                model_name=args.model,
                model_dir=args.model_dir,
                offline=args.offline,
                force_download=args.force_download,
                progress=not args.quiet,
                progress_stream=err_stream,
            )
            log(f"Модель готова: {path}")
            return 0

        if args.offline and args.force_download:
            raise ValueError("Нельзя одновременно использовать --offline и --force-download.")

        mode, output_path, stream_to = _resolve_output_mode(args)
        text = _read_input_text(args, in_stream)

        synth = Synthesizer(
            model_name=args.model,
            model_dir=args.model_dir,
            speaker=args.speaker,
            sample_rate=args.sample_rate,
            device=args.device,
            offline=args.offline,
            force_download=args.force_download,
            progress=not args.quiet,
            progress_stream=err_stream,
        )

        normalize = not args.no_normalize

        if mode == "file":
            assert output_path is not None
            saved = synth.synthesize_to_file(
                text,
                output_path,
                normalize=normalize,
                ssml=args.ssml,
            )
            log(f"Сохранено в файл: {saved}")
        else:
            result = synth.synthesize_to_stream(
                text,
                target=stream_to,
                stream_format=args.stream_format,
                player=args.player,
                normalize=normalize,
                ssml=args.ssml,
            )
            if stream_to == "player":
                log(f"Воспроизведено через {result}.")
        return 0

    except KeyboardInterrupt:
        err_stream.write("\nПрервано пользователем.\n")
        err_stream.flush()
        return 130
    except (ValueError, OSError, ModelError, AudioError) as exc:
        err_stream.write(f"Ошибка: {exc}\n")
        err_stream.flush()
        return 1
