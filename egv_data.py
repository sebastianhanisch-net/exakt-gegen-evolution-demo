"""Erfundene Rucksack-Instanzen mit zwei Zielen (beide maximiert). Alle Daten sind erfunden.

Kulisse: Gegenstände = Sendungen, Gewicht = Ladevolumen, Ziele = Erlös und Pünktlichkeitsgewinn. Zufall nur über SplitMix64 (`egv_rng`) mit festem Zufalls-Seed.
Je Gegenstand: w = 1 + below(20), p1 = 1 + below(R); Familie `unc` (unkorreliert): p2 = 1 + below(R); `neg` (gegenläufig): p2 = clip(R + 1 - p1 + r, 1, R) mit
r = below(2k + 1) - k und k = R // 10; `pos` (gleichläufig, nur als Gegenprobe): p2 = clip(p1 + r, 1, R). Kapazität = Summe der Gewichte // 2."""

from dataclasses import dataclass

import numpy as np

from egv_rng import SplitMix64

FAMILIES = ("unc", "neg", "pos")
W_MAX = 20  # Gewichte (Ladevolumen) 1 bis 20


@dataclass(frozen=True, eq=False)
class Instance:
    w: np.ndarray   # Ladevolumen je Sendung (int64)
    p1: np.ndarray  # Erlös
    p2: np.ndarray  # Pünktlichkeitsgewinn
    cap: int        # Kapazität (Ladevolumen)
    family: str
    R: int
    seed: int

    @property
    def n(self) -> int:
        return len(self.w)


def make_instance(n: int, family: str, R: int, seed: int) -> Instance:
    """Deterministisch aus (n, Familie, Wertebereich R, Zufalls-Seed)."""
    if family not in FAMILIES:
        raise ValueError(f"unbekannte Familie {family!r}")
    if n < 1 or R < 1:
        raise ValueError("n und R müssen mindestens 1 sein")
    rng = SplitMix64(seed)
    k = R // 10
    w, p1, p2 = [], [], []
    for _ in range(n):
        w.append(1 + rng.below(W_MAX))
        a = 1 + rng.below(R)
        p1.append(a)
        if family == "unc":
            b = 1 + rng.below(R)
        elif family == "neg":
            b = min(R, max(1, R + 1 - a + (rng.below(2 * k + 1) - k)))
        else:
            b = min(R, max(1, a + (rng.below(2 * k + 1) - k)))
        p2.append(b)
    to_arr = lambda x: np.array(x, dtype=np.int64)  # noqa: E731
    return Instance(to_arr(w), to_arr(p1), to_arr(p2), int(sum(w)) // 2, family, R, seed)


def is_feasible(inst: Instance, x) -> bool:
    """Unabhängiger Zulässigkeitsprüfer: 0/1-Vektor der richtigen Länge, Ladevolumen höchstens die Kapazität."""
    x = np.asarray(x)
    return x.shape == (inst.n,) and bool(np.isin(x, (0, 1)).all()) and int(x.astype(np.int64) @ inst.w) <= inst.cap


def objectives(inst: Instance, x) -> tuple[int, int]:
    """Erlös und Pünktlichkeitsgewinn einer Auswahl (0/1-Vektor)."""
    x = np.asarray(x).astype(np.int64)
    return int(x @ inst.p1), int(x @ inst.p2)
