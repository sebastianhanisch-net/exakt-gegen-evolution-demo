"""Auswahl aus der Front (nur zwei Ziele): wie viele Punkte braucht man, damit jeder Frontpunkt von einem gewählten Punkt „ε-überdeckt“ wird?

**ε additiv, auf die Spannweite normiert:** Punkt s überdeckt Punkt f mit ε, wenn s in beiden Zielen höchstens ε mal Spannweite schlechter ist als f
(s_j >= f_j - ε * Spannweite_j). Das ist **nicht** die multiplikative ε-Pareto-Menge von Papadimitriou und Yannakakis. Gerechnet wird in ganzen Zahlen:
Fehler(f, s) = max((f1 - s1) * r2, (f2 - s2) * r1) <= ε * r1 * r2 (ε in Prozent: Fehler * 100 <= Prozent * r1 * r2), r_j = Spannweite von Ziel j.

Regeln: **optimal** (kleinste Zahl überdeckender Punkte; in 2D genau durch gierige Intervall-Überdeckung), **gleichmäßig nach Rang** (k Punkte gleichmäßig nach Rang
der Front, Randpunkte inklusive), **gleichmäßig nach Bogenlänge** (k Punkte gleichmäßig entlang der normierten Frontlinie)."""

import math

import numpy as np


def ranges(F: np.ndarray) -> tuple[int, int]:
    """Spannweite der Front in beiden Zielen."""
    return int(F[:, 0].max() - F[:, 0].min()), int(F[:, 1].max() - F[:, 1].min())


def cover_error_scaled(F: np.ndarray, idx) -> tuple[int, int]:
    """Größter Überdeckungsfehler der Auswahl `idx` (Indizes in F) als (Zähler, Nenner) mit Nenner r1 * r2: Fehler in Spannweiten = Zähler / Nenner."""
    r1, r2 = ranges(F)
    S = F[np.asarray(idx, dtype=int)].astype(np.int64)
    d1 = (F[:, 0][:, None] - S[:, 0][None, :]) * r2
    d2 = (F[:, 1][:, None] - S[:, 1][None, :]) * r1
    return int(np.maximum(d1, d2).min(axis=1).max()), r1 * r2


def is_cover(F: np.ndarray, idx, pct: float) -> bool:
    """Überdeckt die Auswahl alle Frontpunkte mit ε = pct Prozent?"""
    num, den = cover_error_scaled(F, idx)
    return num * 100 <= pct * den


def _intervals(F: np.ndarray, pct: float) -> list[tuple[int, int]]:
    """Je Mittelpunkt j das Intervall [a_j, b_j] der von ihm überdeckten Punkte (zusammenhängend, weil die Front monoton ist)."""
    P = len(F)
    r1, r2 = ranges(F)
    Fi = F.astype(np.int64)
    iv = []
    for j in range(P):
        d = np.maximum((Fi[:, 0] - Fi[j, 0]) * r2, (Fi[:, 1] - Fi[j, 1]) * r1) * 100 <= pct * r1 * r2
        cov = np.where(d)[0]
        if not (cov[-1] - cov[0] + 1 == len(cov)):
            raise AssertionError("überdeckte Punkte bilden kein Intervall")
        iv.append((int(cov[0]), int(cov[-1])))
    return iv


def optimal_selection(F: np.ndarray, pct: float, first: bool = False) -> list[int]:
    """Kleinste überdeckende Auswahl (Indizes) durch gierige Intervall-Überdeckung. `first=True` wählt das erste statt des am weitesten reichenden Intervalls
    (absichtlich schlechte Fassung für den Selbsttest)."""
    P = len(F)
    if P == 0:
        return []
    r1, r2 = ranges(F)
    if r1 == 0 or r2 == 0:  # ein einziger Punkt oder entartete Front: jeder Punkt überdeckt alle
        return [0]
    iv = _intervals(F, pct)
    cur, chosen = 0, []
    while cur < P:
        cand = [(j, a, b) for j, (a, b) in enumerate(iv) if a <= cur <= b]
        j, a, b = cand[0] if first else max(cand, key=lambda t: (t[2], -t[0]))  # weitestes Intervall; bei Gleichstand der kleinere Index (nur die Zahl k ist eindeutig, die Auswahl nicht)
        chosen.append(j)
        cur = b + 1
    return chosen


def k_opt(F: np.ndarray, pct: float) -> int:
    """Kleinste Zahl von Punkten, die die ganze Front mit ε = pct Prozent überdecken."""
    return len(optimal_selection(F, pct))


def rank_selection(P: int, k: int) -> list[int]:
    """k Punkte gleichmäßig nach Rang (Randpunkte inklusive)."""
    if k <= 1:
        return [0] if P else []
    return sorted({int(math.floor(i * (P - 1) / (k - 1) + 0.5)) for i in range(k)})


def arc_selection(F: np.ndarray, k: int) -> list[int]:
    """k Punkte gleichmäßig nach Bogenlänge der auf die Spannweite normierten Frontlinie (nächster Punkt je Sollposition; doppelte entfallen)."""
    P = len(F)
    r1, r2 = ranges(F)
    if k <= 1 or P <= 1 or r1 == 0 or r2 == 0:
        return [0] if P else []
    t = [0.0]
    for a, b in zip(F[:-1], F[1:]):
        t.append(t[-1] + math.hypot((int(b[0]) - int(a[0])) / r1, (int(b[1]) - int(a[1])) / r2))
    tt = np.array(t)
    return sorted({int(np.argmin(np.abs(tt - x))) for x in np.linspace(0, tt[-1], k)})


def first_k(F: np.ndarray, pct: float, rule: str) -> int | None:
    """Kleinste Zahl k, bei der die Regel ("rang" oder "bogen") die Front mit ε = pct Prozent überdeckt; None, wenn sie es für kein k bis P tut."""
    P = len(F)
    if P == 1:
        return 1
    for k in range(2, P + 1):
        idx = rank_selection(P, k) if rule == "rang" else arc_selection(F, k)
        if is_cover(F, idx, pct):
            return k
    return None


def k_formula_line(m: int, pct: int) -> int:
    """Geschlossene Formel für eine Gerade mit m ganzzahlig gleichabständigen Punkten und ganzzahligem ε in Prozent: ceil(m / (2 floor(pct (m - 1) / 100) + 1))."""
    return -(-m // (2 * ((pct * (m - 1)) // 100) + 1))


def line_front(m: int) -> np.ndarray:
    """Gerade mit m Punkten: (i, m - 1 - i)."""
    return np.array([(i, m - 1 - i) for i in range(m)], dtype=np.int64)


def segment_cv(F: np.ndarray) -> float:
    """Variationskoeffizient der Abstände benachbarter Frontpunkte (auf die Spannweite normiert): Maß für die Unregelmäßigkeit der Lücken."""
    r1, r2 = ranges(F)
    seg = np.array([math.hypot((int(b[0]) - int(a[0])) / r1, (int(b[1]) - int(a[1])) / r2) for a, b in zip(F[:-1], F[1:])])
    return float(seg.std() / seg.mean())
