"""Vektorisierter Zufallsstrom auf Basis von SplitMix64 (numpy, ganzzahlig, auf jeder Plattform bitgleich).

SplitMix64 ist ein Zähler-Generator: die k-te Ausgabe (k = 1, 2, ...) ist `mix(Zufalls-Seed + k * GAMMA)` modulo 2^64. Darum lassen sich ganze Blöcke
auf einmal erzeugen und liefern genau die Folge von `egv_rng.SplitMix64` (Test: tests/test_vecrng.py). Die Evolution zieht je Generation einige zehntausend Werte;
ein Python-Aufruf je Wert wäre hundertmal langsamer."""

import numpy as np

GAMMA = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1
_G = np.uint64(GAMMA)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_TWO53 = float(1 << 53)


class Stream:
    """Zufallsstrom mit Zufalls-Seed. Jede Methode verbraucht genau so viele 64-Bit-Werte, wie sie Elemente liefert."""

    def __init__(self, seed: int):
        self.seed = np.uint64(seed & MASK)
        self.count = 0  # bisher verbrauchte Ausgaben

    def u64(self, size) -> np.ndarray:
        """Block von 64-Bit-Zufallszahlen (uint64) in der Form `size`."""
        shape = (size,) if isinstance(size, int) else tuple(size)
        total = int(np.prod(shape, dtype=np.int64)) if shape else 1
        k = np.arange(self.count + 1, self.count + 1 + total, dtype=np.uint64)
        self.count += total
        with np.errstate(over="ignore"):
            z = self.seed + k * _G
            z = (z ^ (z >> _S30)) * _M1
            z = (z ^ (z >> _S27)) * _M2
            z = z ^ (z >> _S31)
        return z.reshape(shape)

    def random(self, size) -> np.ndarray:
        """Gleichverteilt in [0, 1) mit 53 Bit, wie `SplitMix64.random`."""
        return (self.u64(size) >> _S11).astype(np.float64) / _TWO53

    def below(self, n: int, size) -> np.ndarray:
        """Ganzzahlen 0..n-1 (Rest der Division, wie `SplitMix64.below`), als int64."""
        return (self.u64(size) % np.uint64(n)).astype(np.int64)

    def permutation(self, n: int) -> np.ndarray:
        """Zufällige Reihenfolge von 0..n-1 (Sortieren von n Zufallszahlen, stabil)."""
        return np.argsort(self.random(n), kind="stable")
