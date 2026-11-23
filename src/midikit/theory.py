"""Small, dependency-free music-theory helpers shared by every module."""
from __future__ import annotations

PC_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_NAME_TO_PC = {
    "C": 0, "B#": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "FB": 4,
    "F": 5, "E#": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9,
    "A#": 10, "BB": 10, "B": 11, "CB": 11,
}

MAJOR = (0, 2, 4, 5, 7, 9, 11)
MODES: dict[str, tuple[int, ...]] = {
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "ionian": (0, 2, 4, 5, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
}
# semitones from the mode's center up to the tonic of its parent major scale
PARENT_OFFSET = {"ionian": 0, "dorian": 10, "phrygian": 8, "lydian": 7,
                 "mixolydian": 5, "aeolian": 3, "locrian": 1}
MAJOR_FAMILY = {"lydian", "ionian", "mixolydian"}

# semitone above center -> degree spelling relative to the major scale
DEGREE_NAMES = ["1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7"]
_DEGREE_BASE = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}


def pc_name(pc: int) -> str:
    return PC_NAMES[pc % 12]


def parse_pc(name: str) -> int:
    key = name.strip().upper()
    if key not in _NAME_TO_PC:
        raise ValueError(f"unknown pitch name: {name!r}")
    return _NAME_TO_PC[key]


def pitch_name(pitch: int) -> str:
    """MIDI pitch -> name using Ableton's octave convention (60 = C3)."""
    return f"{PC_NAMES[pitch % 12]}{pitch // 12 - 2}"


def degree_to_semitones(token: str) -> int:
    """'#4' -> 6, 'b7' -> 10, '1' -> 0."""
    acc = 0
    i = 0
    while i < len(token) and token[i] in "b#":
        acc += 1 if token[i] == "#" else -1
        i += 1
    num = int(token[i:])
    if num not in _DEGREE_BASE:
        raise ValueError(f"bad degree: {token!r}")
    return (_DEGREE_BASE[num] + acc) % 12


def mode_parent(center: int, mode: str) -> int:
    """Pitch class of the parent major scale ('collection') of a mode on a center."""
    return (center + PARENT_OFFSET[mode]) % 12


def fifths_distance(parent_a: int, parent_b: int) -> int:
    """Steps around the circle of fifths between two diatonic collections (0..6)."""
    d = ((parent_b - parent_a) * 7) % 12
    return min(d, 12 - d)


def shared_pcs(parent_a: int, parent_b: int) -> int:
    a = {(parent_a + x) % 12 for x in MAJOR}
    b = {(parent_b + x) % 12 for x in MAJOR}
    return len(a & b)
