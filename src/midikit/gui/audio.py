"""A small built-in synth so a clip can be heard before it goes into Live.

It is a rough audition sound, not the instrument: notes become a soft plucked tone
rendered to a WAV file, which Windows plays through its default output. No Qt here.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from ..io import Piece

RATE = 22050
TAIL_SECONDS = 1.2
_PARTIALS = ((1, 1.0), (2, 0.42), (3, 0.17), (4, 0.06))


def seconds_per_tick(piece: Piece, bpm: float) -> float:
    return 60.0 / (bpm * piece.tpb)


def clip_seconds(piece: Piece, bpm: float) -> float:
    return piece.length_ticks * seconds_per_tick(piece, bpm)


def render(piece: Piece, bpm: float = 110.0, loop: bool = False) -> np.ndarray:
    """Mono int16 samples. With `loop`, the buffer is exactly the clip's length and note
    tails wrap round to the start, so it repeats without a click."""
    spt = seconds_per_tick(piece, bpm)
    length = max(1, int(round(piece.length_ticks * spt * RATE)))
    total = length if loop else length + int(TAIL_SECONDS * RATE)
    out = np.zeros(total, dtype=np.float64)
    attack = int(0.004 * RATE)
    for n in piece.notes:
        start = int(round(n.onset * spt * RATE))
        held = max(int(n.dur * spt * RATE), attack * 2)
        release = int(0.18 * RATE)
        size = held + release
        t = np.arange(size) / RATE
        freq = 440.0 * 2 ** ((n.pitch - 69) / 12)
        tone = np.zeros(size)
        for k, amp in _PARTIALS:
            if freq * k < RATE / 2:
                tone += amp * np.exp(-t * (1.6 + 1.1 * k)) * np.sin(2 * np.pi * freq * k * t)
        env = np.ones(size)
        env[:attack] = np.linspace(0.0, 1.0, attack)
        env[held:] = np.linspace(1.0, 0.0, release) ** 2
        tone *= env * (0.25 + 0.75 * n.velocity / 127) * (1.25 - 0.5 * min(1.0, max(0.0, (n.pitch - 36) / 60)))
        if loop:
            idx = (start + np.arange(size)) % total
            np.add.at(out, idx, tone)
        else:
            end = min(total, start + size)
            if end > start:
                out[start:end] += tone[: end - start]
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0:
        out *= 0.85 / peak
    return (out * 32767).astype(np.int16)


def write_wav(samples: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return path


class Player:
    """Plays one WAV at a time. Windows: winsound (standard library). Elsewhere: the
    first of afplay / paplay / aplay that is installed, without looping."""

    def __init__(self):
        self._proc: subprocess.Popen | None = None
        self._cmd: list[str] | None = None
        if sys.platform != "win32":
            for cmd in (["afplay"], ["paplay"], ["aplay", "-q"]):
                if shutil.which(cmd[0]):
                    self._cmd = cmd
                    break

    @property
    def available(self) -> bool:
        return sys.platform == "win32" or self._cmd is not None

    @property
    def can_loop(self) -> bool:
        return sys.platform == "win32"

    def play(self, wav: str | Path, loop: bool = False) -> bool:
        self.stop()
        if sys.platform == "win32":
            import winsound

            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
            if loop:
                flags |= winsound.SND_LOOP
            try:
                winsound.PlaySound(str(wav), flags)
            except RuntimeError:
                return False
            return True
        if self._cmd is None:
            return False
        try:
            self._proc = subprocess.Popen(self._cmd + [str(wav)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            return False
        return True

    def stop(self) -> None:
        if sys.platform == "win32":
            import winsound

            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except RuntimeError:
                pass
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
            self._proc = None
