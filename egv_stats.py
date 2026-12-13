"""Statistik der Messungen: Mittel, Standardfehler, gepaarte Differenzen (Instanz für Instanz), Zählung verschieden ordnender Instanzen."""

import math

import numpy as np


def mean_se(values) -> tuple[float, float]:
    """Mittel und Standardfehler (Stichprobenstandardabweichung / sqrt(k)); NaN-Werte werden übergangen, bei weniger als 2 Werten ist der Standardfehler NaN."""
    a = np.asarray(values, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return float("nan"), float("nan")
    if len(a) == 1:
        return float(a[0]), float("nan")
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(len(a)))


def paired(diffs) -> tuple[float, float, float]:
    """Gepaarte Auswertung der Differenzen je Instanz: (Mittel, Standardfehler, z = Mittel / Standardfehler). Bei Standardfehler 0: z = 0 (alle Differenzen 0) oder ±unendlich."""
    m, se = mean_se(diffs)
    if math.isnan(se):
        return m, se, float("nan")
    if se == 0:
        return m, se, 0.0 if m == 0 else math.copysign(math.inf, m)
    return m, se, m / se


def n_discordant(d_a, d_b) -> int:
    """In wie vielen Instanzen haben zwei Maße Differenzen mit verschiedenem Vorzeichen (also verschiedene Rangfolge der beiden Verfahren)?"""
    a, b = np.sign(np.asarray(d_a, dtype=float)), np.sign(np.asarray(d_b, dtype=float))
    return int((a != b).sum())


def n_positive(d) -> int:
    """In wie vielen Instanzen ist die Differenz positiv (das erste Verfahren liegt vorn)?"""
    return int((np.asarray(d, dtype=float) > 0).sum())


def format_range(lo: float, hi: float, digits: int = 2) -> str:
    """„0,52 bis 0,81“ mit Dezimalkomma."""
    return f"{lo:.{digits}f} bis {hi:.{digits}f}".replace(".", ",")


def de(x: float, digits: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{digits}f}".replace(".", ",")
