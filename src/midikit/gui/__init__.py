"""Desktop app (PySide6). Install with the `gui` extra; start with `midikit gui`,
`midikit-gui`, or by double-clicking "MIDI Toolkit.bat" on Windows."""
from __future__ import annotations

import sys

NEEDS_QT = 'The window needs PySide6. Install it with:  uv sync --all-extras   (or: pip install "midikit[gui]")'


def main(argv: list[str] | None = None) -> int:
    try:
        from .app import main as run
    except ImportError as e:
        message = f"{NEEDS_QT}\n\n({e})"
        if sys.platform == "win32":             # started without a console: say it in a box
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "MIDI Toolkit", 0x10)
        else:
            print(message, file=sys.stderr)
        return 1
    return run(argv)
