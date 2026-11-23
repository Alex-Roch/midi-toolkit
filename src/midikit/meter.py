"""Meter, bar map and quantization measurement. Nothing here alters note data."""
from __future__ import annotations

from dataclasses import dataclass

from .io import Piece


@dataclass(frozen=True)
class Meter:
    num: int
    den: int
    tpb: int

    @property
    def bar_ticks(self) -> int:
        return self.num * self.tpb * 4 // self.den

    @property
    def beat_ticks(self) -> int:
        """Felt beat: dotted quarter in compound meters, else the denominator unit."""
        if self.den == 8 and self.num % 3 == 0 and self.num > 3:
            return self.tpb * 3 // 2
        return self.tpb * 4 // self.den

    @property
    def grid(self) -> int:
        """Analysis grid: one sixteenth note."""
        return self.tpb // 4

    @property
    def label(self) -> str:
        return f"{self.num}/{self.den}"


def piece_meter(piece: Piece, override: str | None = None) -> Meter:
    if override:
        num, den = (int(x) for x in override.split("/"))
        return Meter(num, den, piece.tpb)
    _, num, den = piece.time_sigs[0]
    return Meter(num, den, piece.tpb)


def n_bars(piece: Piece, meter: Meter) -> int:
    return max(1, -(-piece.length_ticks // meter.bar_ticks))


def quantization(piece: Piece, meter: Meter) -> dict:
    """How closely onsets sit on the 1/16 grid, and whether velocities vary."""
    g = meter.grid
    if not piece.notes:
        return {"on_grid": 1.0, "mean_dev_ticks": 0.0, "entry": "empty"}
    devs = [min(n.onset % g, g - n.onset % g) for n in piece.notes]
    on_grid = sum(d == 0 for d in devs) / len(devs)
    flat_vel = len({n.velocity for n in piece.notes}) == 1
    if on_grid >= 0.98:
        entry = "step-entered" if flat_vel else "quantized"
    elif on_grid >= 0.6:
        entry = "partly quantized"
    else:
        entry = "performed"
    return {"on_grid": round(on_grid, 3), "mean_dev_ticks": round(sum(devs) / len(devs), 2),
            "entry": entry, "flat_velocity": flat_vel}


def snap(tick: int, grid: int) -> int:
    return int(round(tick / grid)) * grid
