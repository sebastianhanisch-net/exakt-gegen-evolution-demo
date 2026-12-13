"""Die Wahrheit: die ganze Pareto-Front des zweikriteriellen Rucksacks (beide Ziele maximiert).

Zwei unabhängige Wege: Aufzählung aller 2^n Teilmengen (n <= 20) und Nemhauser-Ullmann-DP (Zustand = Gewicht, p1, p2). Die Front ist die Menge der
Zielvektoren (gleiche Vektoren zählen einmal; mehrere Teilmengen können denselben Vektor erreichen). Zähleinheit der DP: **DP-Zustände** (nichtdominierte
Tripel nach jedem Gegenstand), nicht zu verwechseln mit Zuständen über der Kapazität."""

import bisect

import numpy as np

from egv_data import Instance

ENUM_MAX_N = 20


def nd_filter(p1, p2) -> np.ndarray:
    """Nichtdominierte Vektoren (Maximierung) aus zwei Arrays; gleiche Vektoren einmal. Rückgabe (k, 2), nach f1 aufsteigend (f2 fallend)."""
    p1 = np.asarray(p1, dtype=np.int64)
    p2 = np.asarray(p2, dtype=np.int64)
    if len(p1) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    order = np.lexsort((-p2, -p1))  # f1 absteigend, dann f2 absteigend
    a, b = p1[order], p2[order]
    runmax = np.maximum.accumulate(b)
    prev = np.concatenate(([-1], runmax[:-1]))
    keep = b > prev  # strikt größeres f2 als alle Punkte mit größerem oder gleichem f1
    fa, fb = a[keep], b[keep]
    idx = np.argsort(fa, kind="stable")
    return np.stack([fa[idx], fb[idx]], axis=1)


def enum_front(inst: Instance) -> np.ndarray:
    """Wahrheit 1: Aufzählung aller 2^n Teilmengen (n <= 20)."""
    if inst.n > ENUM_MAX_N:
        raise ValueError(f"Aufzählung nur bis n = {ENUM_MAX_N}")
    W = np.zeros(1, dtype=np.int64)
    A = np.zeros(1, dtype=np.int64)
    B = np.zeros(1, dtype=np.int64)
    for i in range(inst.n):
        W = np.concatenate([W, W + inst.w[i]])
        A = np.concatenate([A, A + inst.p1[i]])
        B = np.concatenate([B, B + inst.p2[i]])
    ok = W <= inst.cap
    return nd_filter(A[ok], B[ok])


def dp_front(inst: Instance, max_states: int | None = None) -> tuple[np.ndarray, list[int]]:
    """Wahrheit 2: Nemhauser-Ullmann. Gibt (Front, DP-Zustände je Gegenstand) zurück.

    Zustand (w, a, b) wird gestrichen, wenn ein Zustand mit höchstens gleichem Gewicht und mindestens gleichen Profiten existiert (gleiche Tripel einmal)."""
    W = np.zeros(1, dtype=np.int64)
    A = np.zeros(1, dtype=np.int64)
    B = np.zeros(1, dtype=np.int64)
    counts: list[int] = []
    for i in range(inst.n):
        W2 = W + inst.w[i]
        feas = W2 <= inst.cap
        Wn = np.concatenate([W, W2[feas]])
        An = np.concatenate([A, A[feas] + inst.p1[i]])
        Bn = np.concatenate([B, B[feas] + inst.p2[i]])
        order = np.lexsort((-Bn, -An, Wn))  # Gewicht aufsteigend, dann a absteigend, dann b absteigend
        Wn, An, Bn = Wn[order], An[order], Bn[order]
        keep = np.zeros(len(Wn), dtype=bool)
        s1: list[int] = []  # Treppe der bisher behaltenen (kleineres oder gleiches Gewicht): a aufsteigend, b fallend
        s2: list[int] = []
        Al, Bl = An.tolist(), Bn.tolist()
        for j in range(len(Al)):
            a, b = Al[j], Bl[j]
            k = bisect.bisect_left(s1, a)
            if k < len(s1) and s2[k] >= b:
                continue  # dominiert oder gleicher Vektor bei kleinerem/gleichem Gewicht
            keep[j] = True
            m = k
            while m > 0 and s2[m - 1] <= b:
                m -= 1
            e = k
            while e < len(s1) and s1[e] == a:
                e += 1
            s1[m:e] = [a]
            s2[m:e] = [b]
        W, A, B = Wn[keep], An[keep], Bn[keep]
        counts.append(int(len(W)))
        if max_states is not None and len(W) > max_states:
            raise MemoryError(f"DP-Zustände {len(W)} über der Grenze {max_states}")
    return nd_filter(A, B), counts


def front(inst: Instance) -> np.ndarray:
    """Die Front der Instanz (DP; für n <= 20 prüft der Test sie gegen die Aufzählung)."""
    return dp_front(inst)[0]


def supported_mask(F: np.ndarray) -> np.ndarray:
    """Unterstützt = auf der oberen konvexen Hülle der Front (Hüllenecken und Punkte auf Hüllenkanten), in ganzzahliger Arithmetik. F nach f1 aufsteigend."""
    pts = [(int(a), int(b)) for a, b in F]
    hull: list[tuple[int, int]] = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    sup = set(hull)
    for (x1, y1), (x2, y2) in zip(hull[:-1], hull[1:]):
        for p in pts:
            if x1 < p[0] < x2 and (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) == 0:
                sup.add(p)
    return np.array([p in sup for p in pts], dtype=bool)


def found_mask(F: np.ndarray, archive: np.ndarray) -> np.ndarray:
    """Welche Frontpunkte stehen im Archiv (als Zielvektor)?"""
    seen = set(map(tuple, np.asarray(archive).tolist()))
    return np.array([tuple(f) in seen for f in np.asarray(F).tolist()], dtype=bool)


def hypervolume(points, ref) -> int:
    """Hypervolumen (Fläche) der Menge in 2D, Maximierung, Referenzpunkt `ref` hinter allen Punkten. Ganzzahlig, wenn Punkte und ref ganzzahlig sind."""
    pts = np.asarray(points)
    if len(pts) == 0:
        return 0
    G = nd_filter(pts[:, 0], pts[:, 1])
    area, prev = 0, ref[0]
    for a, b in G.tolist():
        area += (a - prev) * (b - ref[1])
        prev = a
    return area


def reference_points(F: np.ndarray) -> dict[str, tuple[float, float]]:
    """Drei Referenzpunkte für das Hypervolumen: Nadir - 1 (Standard), dazu 0,1 und 1,0 Spannweite weiter weg. Nadir = Spaltenminimum der Front (nicht der zulässigen Menge)."""
    nad = (int(F[:, 0].min()) - 1, int(F[:, 1].min()) - 1)
    sp = (int(F[:, 0].max() - F[:, 0].min()), int(F[:, 1].max() - F[:, 1].min()))
    return {"nadir": (float(nad[0]), float(nad[1])),
            "fern01": (nad[0] - 0.1 * sp[0], nad[1] - 0.1 * sp[1]),
            "fern10": (nad[0] - 1.0 * sp[0], nad[1] - 1.0 * sp[1])}


def group_masks(F: np.ndarray) -> dict[str, np.ndarray]:
    """Gruppen der Frontpunkte nach Lage und Stützung (für die Frage „wo fehlt es?“): Drittel nach Rang, Randpunkte, unterstützt / nicht unterstützt."""
    P = len(F)
    idx = np.arange(P)
    pos = idx / max(P - 1, 1)
    ter = np.where(pos < 1 / 3, 0, np.where(pos < 2 / 3, 1, 2))
    sup = supported_mask(F)
    edge2 = (idx == 0) | (idx == P - 1)
    return {"unterstuetzt": sup, "nicht_unterstuetzt": ~sup, "drittel1": ter == 0, "drittel2": ter == 1, "drittel3": ter == 2,
            "mitte_nicht_unterstuetzt": (ter == 1) & ~sup, "rand_nicht_unterstuetzt": (ter != 1) & ~sup, "randpunkte": edge2}
