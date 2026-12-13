"""Handbeispiel (acht erfundene Sendungen) und unabhängige Aufzählung in reinem Python für die Tests."""

HAND_W = [3, 5, 4, 2, 6, 4, 3, 5]    # Ladevolumen, Summe 32, Kapazität 16
HAND_P1 = [8, 3, 6, 2, 9, 4, 7, 1]   # Erlös
HAND_P2 = [2, 8, 3, 7, 1, 6, 4, 9]   # Pünktlichkeitsgewinn
# Von Hand (Aufzählung der 136 zulässigen Teilmengen): die Front hat acht Punkte, (14, 26) wird von zwei Teilmengen erreicht.
HAND_FRONT = [(10, 30), (13, 28), (14, 26), (16, 25), (19, 23), (27, 22), (28, 13), (30, 10)]
HAND_SUPPORTED = {(10, 30), (27, 22), (30, 10)}


def brute_front(inst):
    """Unabhängige Aufzählung in reinem Python (Bitmasken), nur für kleine n; Ergebnis nach f1 aufsteigend."""
    pts = set()
    n = inst.n
    for mask in range(1 << n):
        w = a = b = 0
        for j in range(n):
            if (mask >> j) & 1:
                w += int(inst.w[j])
                a += int(inst.p1[j])
                b += int(inst.p2[j])
        if w <= inst.cap:
            pts.add((a, b))
    return sorted(p for p in pts if not any(q[0] >= p[0] and q[1] >= p[1] and q != p for q in pts))
