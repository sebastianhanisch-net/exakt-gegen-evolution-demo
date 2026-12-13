"""NSGA-II und MOEA/D für den zweikriteriellen 0/1-Rucksack (beide Ziele maximiert), eigene Implementierung ohne Bibliothek.

Gemeinsam: Binärkodierung, uniformer Crossover (Wahrscheinlichkeit 0,9), Bit-Flip-Mutation mit Rate `mut / n`, **Reparatur**: Ist die Auswahl zu schwer, werden die
gewählten Gegenstände mit dem kleinsten Quotienten (lam * p1 / Mittel(p1) + (1 - lam) * p2 / Mittel(p2)) / Gewicht entfernt (Gleichstand: kleinerer Index zuerst),
solange der Überschuss noch nicht abgebaut ist; lam ist je Individuum zufällig. Zufall nur über `egv_vecrng.Stream` (SplitMix64).

**Zähleinheit: Auswertungen.** Jedes Individuum nach der Reparatur zählt eine Auswertung, die Anfangspopulation eingeschlossen: N + Generationen * N = Budget.
**Archiv:** die nichtdominierte Menge aller je gesehenen Zielvektoren (zulässig, nach der Reparatur); „gefunden“ heißt: Frontpunkt steht im Archiv."""

import time
from dataclasses import dataclass, field

import numpy as np

from egv_data import Instance
from egv_truth import nd_filter
from egv_vecrng import Stream

PC = 0.9  # Crossover-Wahrscheinlichkeit
DELTA = 0.9  # MOEA/D: Wahrscheinlichkeit, Eltern aus der Nachbarschaft zu wählen
NR = 2  # MOEA/D: höchstens so viele Ersetzungen je Kind
STANDARD = {"nsga2": {"N": 100, "mut": 1.0}, "moead": {"N": 100, "T": 20, "mut": 1.0}}
ALGOS = ("nsga2", "moead")


class Problem:
    """Instanz mit Hilfsgrößen für Bewertung und Reparatur."""

    def __init__(self, inst: Instance):
        self.inst = inst
        self.n = inst.n
        self.w, self.p1, self.p2, self.cap = inst.w, inst.p1, inst.p2, inst.cap
        self.p1n = self.p1 / self.p1.mean()
        self.p2n = self.p2 / self.p2.mean()
        self.wf = self.w.astype(float)

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Zielvektoren (M, 2) einer Population (bool, (M, n))."""
        Xi = X.astype(np.int64)
        return np.stack([Xi @ self.p1, Xi @ self.p2], axis=1)

    def repair(self, X: np.ndarray, stream: Stream) -> np.ndarray:
        """Zu schwere Individuen reparieren (siehe Modulkopf); zulässige bleiben unverändert. Verbraucht je zu schwerem Individuum eine Zufallszahl lam."""
        W = X.astype(np.int64) @ self.w
        over = np.where(W > self.cap)[0]
        if len(over) == 0:
            return X
        Xo = X[over]
        m = len(over)
        lam = stream.random((m, 1))
        ratio = (lam * self.p1n[None, :] + (1 - lam) * self.p2n[None, :]) / self.wf[None, :]
        order = np.argsort(ratio, axis=1, kind="stable")
        Xs = np.take_along_axis(Xo, order, axis=1)
        ws = np.take_along_axis(np.broadcast_to(self.w, (m, self.n)), order, axis=1) * Xs
        cum = np.cumsum(ws, axis=1)
        excess = (W[over] - self.cap)[:, None]
        drop = Xs & ((cum - ws) < excess)  # entfernt wird, wem noch zu viel Gewicht vorausgeht
        Xs = Xs & ~drop
        Xn = np.zeros_like(Xo)
        np.put_along_axis(Xn, order, Xs, axis=1)
        out = X.copy()
        out[over] = Xn
        return out


def make_children(prob: Problem, P1: np.ndarray, P2: np.ndarray, mut: float, stream: Stream) -> np.ndarray:
    """Uniformer Crossover (mit Wahrscheinlichkeit PC, sonst Kopie von P1), Bit-Flip-Mutation mit Rate mut / n, Reparatur."""
    M, n = P1.shape
    mask = stream.random((M, n)) < 0.5
    cross = stream.random((M, 1)) < PC
    C = np.where(cross & mask, P2, P1)
    flip = stream.random((M, n)) < (mut / n)
    return prob.repair(C ^ flip, stream)


def ranks_max(F: np.ndarray, need: int) -> np.ndarray:
    """Nichtdominierte Ränge (Maximierung) nach der Definition, bis mindestens `need` Individuen eingeordnet sind (Rest: -1)."""
    M = len(F)
    a, b = F[:, 0], F[:, 1]
    D = (a[:, None] >= a[None, :]) & (b[:, None] >= b[None, :]) & ((a[:, None] > a[None, :]) | (b[:, None] > b[None, :]))  # D[i, j]: i dominiert j
    cnt = D.sum(axis=0)
    rank = np.full(M, -1)
    remaining = np.ones(M, bool)
    r = done = 0
    while done < need and remaining.any():
        cur = remaining & (cnt == 0)
        if not cur.any():
            break
        rank[cur] = r
        done += int(cur.sum())
        remaining &= ~cur
        cnt = cnt - D[cur].sum(axis=0)
        r += 1
    return rank


def crowding(G: np.ndarray) -> np.ndarray:
    """Crowding-Distance einer Front G (k, 2): Randpunkte unendlich, sonst Summe über beide Ziele (Lücke der Nachbarn / Spannweite)."""
    k = len(G)
    d = np.zeros(k)
    if k <= 2:
        d[:] = np.inf
        return d
    for j in range(2):
        o = np.argsort(G[:, j], kind="stable")
        span = G[o[-1], j] - G[o[0], j]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 0:
            d[o[1:-1]] += (G[o[2:], j] - G[o[:-2], j]) / span
    return d


def _dedupe(X: np.ndarray, F: np.ndarray, stream: Stream) -> tuple[np.ndarray, np.ndarray]:
    """Gleiche Zielvektoren nur einmal (zufällig gewählt, welches Individuum bleibt)."""
    perm = stream.permutation(len(X))
    X, F = X[perm], F[perm]
    _, idx = np.unique(F[:, 0] * 10_000_000 + F[:, 1], return_index=True)
    idx = np.sort(idx)
    return X[idx], F[idx]


def _rank_crowd(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rk = ranks_max(F, len(F))
    cr = np.zeros(len(F))
    for r in range(int(rk.max()) + 1):
        idx = np.where(rk == r)[0]
        cr[idx] = crowding(F[idx].astype(float))
    return rk, cr


def _better(rank, crowd, a, b, coin):
    """Binäres Turnier: besserer Rang, dann größere Crowding-Distance, dann Münzwurf."""
    return (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b])) | ((rank[a] == rank[b]) & (crowd[a] == crowd[b]) & coin)


@dataclass
class EvoResult:
    archive: np.ndarray                                  # nichtdominierte Menge aller gesehenen Vektoren (k, 2), nach f1 aufsteigend
    evals: int                                           # genau das Budget
    generations: int
    snaps: dict = field(default_factory=dict)            # Zwischenstände: {Auswertungen: Archiv}
    times: dict = field(default_factory=dict)            # Sekunden (Wanduhr) bis zum Zwischenstand
    seconds: float = 0.0


def _archive_update(arch: np.ndarray, F: np.ndarray) -> np.ndarray:
    A = np.vstack([arch, F]) if len(arch) else F
    return nd_filter(A[:, 0], A[:, 1])


def nsga2(prob: Problem, N: int, mut: float, budget: int, seed: int, ckpts=()) -> EvoResult:
    """NSGA-II: binäres Turnier nach Rang und Crowding, Überleben nach Rang, dann Crowding (Gleichstand zufällig)."""
    if budget < N:
        raise ValueError("Das Budget muss mindestens die Anfangspopulation (N Auswertungen) umfassen")
    t0 = time.perf_counter()
    stream = Stream(seed)
    X = prob.repair(stream.random((N, prob.n)) < 0.5, stream)
    F = prob.evaluate(X)
    evals = N
    arch = _archive_update(np.zeros((0, 2), dtype=np.int64), F)
    res = EvoResult(arch, evals, 0)
    ck = sorted(ckpts)
    ci = 0
    X, F = _dedupe(X, F, stream)
    rank, crowd = _rank_crowd(F)
    while evals < budget:
        M = len(X)
        a, b = stream.below(M, N), stream.below(M, N)
        p_idx = np.where(_better(rank, crowd, a, b, stream.random(N) < 0.5), a, b)
        a2, b2 = stream.below(M, N), stream.below(M, N)
        q_idx = np.where(_better(rank, crowd, a2, b2, stream.random(N) < 0.5), a2, b2)
        nchild = min(N, budget - evals)
        C = make_children(prob, X[p_idx[:nchild]], X[q_idx[:nchild]], mut, stream)
        Fc = prob.evaluate(C)
        evals += nchild
        res.generations += 1
        arch = _archive_update(arch, Fc)
        XP, FP = _dedupe(np.vstack([X, C]), np.vstack([F, Fc]), stream)
        rk = ranks_max(FP, N)
        sel: list[int] = []
        cr_all = np.zeros(len(XP))
        r = 0
        while len(sel) < N:
            idx = np.where(rk == r)[0]
            if len(idx) == 0:
                break
            cd = crowding(FP[idx].astype(float))
            cr_all[idx] = cd
            if len(sel) + len(idx) <= N:
                sel.extend(idx.tolist())
            else:
                perm = stream.permutation(len(idx))  # Gleichstand zufällig auflösen
                o = perm[np.argsort(-cd[perm], kind="stable")]
                sel.extend(idx[o[: N - len(sel)]].tolist())
            r += 1
        sel_a = np.array(sel)
        X, F = XP[sel_a], FP[sel_a]
        rank, crowd = rk[sel_a], cr_all[sel_a]
        while ci < len(ck) and evals >= ck[ci]:
            res.snaps[ck[ci]] = arch.copy()
            res.times[ck[ci]] = time.perf_counter() - t0
            ci += 1
    while ci < len(ck):
        res.snaps[ck[ci]] = arch.copy()
        res.times[ck[ci]] = time.perf_counter() - t0
        ci += 1
    res.archive, res.evals = arch, evals
    res.seconds = time.perf_counter() - t0
    return res


def moead(prob: Problem, N: int, T: int, mut: float, budget: int, seed: int, ckpts=()) -> EvoResult:
    """MOEA/D mit Tschebyscheff-Skalarisierung (Ideal = Archivmaximum, Skalierung = Archivspannweite), N Teilprobleme mit gleichmäßigen Gewichten,
    Nachbarschaft = die T nächsten Gewichte; je Generation entstehen die Kinder aus der Elternpopulation, danach ersetzt jedes Kind nacheinander
    höchstens NR schlechtere Lösungen seiner Nachbarschaft (mit Wahrscheinlichkeit 1 - DELTA der ganzen Population)."""
    if not 2 <= T <= N:
        raise ValueError("T muss zwischen 2 und N liegen")
    if budget < N:
        raise ValueError("Das Budget muss mindestens die Anfangspopulation (N Auswertungen) umfassen")
    t0 = time.perf_counter()
    stream = Stream(seed)
    lam1 = np.linspace(0.0, 1.0, N)
    lam = np.maximum(np.stack([lam1, 1 - lam1], axis=1), 1e-6)
    nb = np.argsort(np.abs(lam1[:, None] - lam1[None, :]), axis=1, kind="stable")[:, :T]
    X = prob.repair(stream.random((N, prob.n)) < 0.5, stream)
    F = prob.evaluate(X).astype(float)
    evals = N
    arch = _archive_update(np.zeros((0, 2), dtype=np.int64), F.astype(np.int64))
    res = EvoResult(arch, evals, 0)
    ck = sorted(ckpts)
    ci = 0
    allidx = np.arange(N)
    while evals < budget:
        z = arch.max(axis=0).astype(float)
        rg = np.maximum(z - arch.min(axis=0).astype(float), 1.0)
        use_nb = stream.random(N) < DELTA
        size = np.where(use_nb, T, N).astype(np.uint64)
        ia = (stream.u64(N) % size).astype(np.int64)
        ib = (stream.u64(N) % (size - np.uint64(1))).astype(np.int64)
        ib = ib + (ib >= ia)  # zwei verschiedene Eltern aus dem Pool
        pa = np.where(use_nb, nb[allidx, np.minimum(ia, T - 1)], ia)
        pb = np.where(use_nb, nb[allidx, np.minimum(ib, T - 1)], ib)
        nchild = min(N, budget - evals)
        C = make_children(prob, X[pa[:nchild]], X[pb[:nchild]], mut, stream)
        Fc = prob.evaluate(C).astype(float)
        evals += nchild
        res.generations += 1
        arch = _archive_update(arch, Fc.astype(np.int64))
        z = np.maximum(z, arch.max(axis=0).astype(float))
        order = stream.permutation(nchild)
        keys = stream.random((nchild, N))
        for i in order:
            if use_nb[i]:
                cand = nb[i][np.argsort(keys[i, :T], kind="stable")]
            else:
                cand = np.argsort(keys[i], kind="stable")
            gn = np.max(lam[cand] * (z - Fc[i][None, :]) / rg, axis=-1)
            go = np.max(lam[cand] * (z[None, :] - F[cand]) / rg, axis=-1)
            for k in np.where(gn < go)[0][:NR]:
                j = cand[k]
                X[j] = C[i]
                F[j] = Fc[i]
        while ci < len(ck) and evals >= ck[ci]:
            res.snaps[ck[ci]] = arch.copy()
            res.times[ck[ci]] = time.perf_counter() - t0
            ci += 1
    while ci < len(ck):
        res.snaps[ck[ci]] = arch.copy()
        res.times[ck[ci]] = time.perf_counter() - t0
        ci += 1
    res.archive, res.evals = arch, evals
    res.seconds = time.perf_counter() - t0
    return res


def run(algo: str, prob: Problem, cfg: dict, budget: int, seed: int, ckpts=()) -> EvoResult:
    """Ein Lauf des Verfahrens `algo` ("nsga2" oder "moead") mit der Einstellung `cfg` (N, mut, bei MOEA/D auch T)."""
    if algo == "nsga2":
        return nsga2(prob, int(cfg["N"]), float(cfg["mut"]), budget, seed, ckpts)
    if algo == "moead":
        return moead(prob, int(cfg["N"]), int(cfg["T"]), float(cfg["mut"]), budget, seed, ckpts)
    raise ValueError(f"unbekanntes Verfahren {algo!r}")
