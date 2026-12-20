"""Allow running the package via `python3 -m voice_over`."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
