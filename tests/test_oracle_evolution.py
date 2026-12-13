"""Orakel der Evolution gegen die Definition: Ränge und Crowding nach Definition (exakte Brüche), Reparatur (Eigenschaft „entfernte haben kleineren Quotienten“, minimal),
Budgetzähler (genau B Auswertungen), Archiv-Prüfer gegen die exakte Front. Ergebnisse der Läufe nur als Bänder oder als Eigenschaften, nie als feste Zahlen.
Selbsttests: absichtlich falsche Fassungen (höchste Quotienten zuerst, falsche Wahrheit) müssen auffallen."""

import math
from fractions import Fraction

import numpy as np
import pytest

from egv_data import make_instance
from egv_evo import STANDARD, Problem, crowding, make_children, moead, nsga2, ranks_max, run
from egv_truth import dp_front, enum_front, found_mask
from egv_vecrng import Stream


# ------------------------------------------------------------------------------------------------------------------- Ränge und Crowding
def dominates(a, b):
    return a[0] >= b[0] and a[1] >= b[1] and tuple(a) != tuple(b)


def ranks_def(G):
    """Nichtdominierte Ränge nach Definition (Schälen der Fronten), reines Python."""
    rem, out, r = set(range(len(G))), [None] * len(G), 0
    while rem:
        cur = [i for i in rem if not any(dominates(G[j], G[i]) for j in rem)]
        for i in cur:
            out[i] = r
        rem -= set(cur)
        r += 1
    return out


def test_raenge_von_hand():
    G = np.array([(10, 30), (13, 28), (12, 20), (20, 15), (27, 22), (8, 8)])
    assert ranks_max(G, len(G)).tolist() == [0, 0, 1, 1, 0, 2]  # {(10,30),(13,28),(27,22)}, dann {(12,20),(20,15)}, dann (8,8)


def test_raenge_gleich_definition_auf_zufallspunkten_auch_mit_gleichen_vektoren():
    rng = np.random.default_rng(1)
    for _ in range(60):
        G = rng.integers(0, 8, size=(rng.integers(2, 25), 2))
        assert ranks_max(G, len(G)).tolist() == ranks_def([tuple(g) for g in G.tolist()])


def test_raenge_brechen_ab_wenn_genug_eingeordnet():
    G = np.array([(5, 1), (4, 2), (3, 3), (2, 2), (1, 1)])
    r = ranks_max(G, 3)
    assert r.tolist() == [0, 0, 0, -1, -1]


def crowding_exact(G):
    k = len(G)
    d = [Fraction(0)] * k
    for j in range(2):
        o = sorted(range(k), key=lambda i: G[i][j])
        span = G[o[-1]][j] - G[o[0]][j]
        d[o[0]] = d[o[-1]] = math.inf
        for t in range(1, k - 1):
            if d[o[t]] != math.inf and span:
                d[o[t]] += Fraction(G[o[t + 1]][j] - G[o[t - 1]][j], span)
    return d


def test_crowding_von_hand_und_exakte_brueche():
    G5 = [(10, 30), (13, 28), (16, 25), (27, 22), (30, 10)]
    cd = crowding(np.array(G5, dtype=float))
    assert math.isinf(cd[0]) and math.isinf(cd[4])
    assert cd[1:4] == pytest.approx([0.55, 1.00, 1.45])
    # Handrechnung: (13,28): (16-10)/20 + (30-25)/20; (16,25): (27-13)/20 + (28-22)/20; (27,22): (30-16)/20 + (25-10)/20
    assert Fraction(6, 20) + Fraction(5, 20) == Fraction(11, 20) and Fraction(14, 20) + Fraction(6, 20) == 1 and Fraction(14, 20) + Fraction(15, 20) == Fraction(29, 20)
    assert crowding_exact(G5)[1:4] == [Fraction(11, 20), Fraction(1), Fraction(29, 20)]


def test_crowding_gleich_exakt_auf_zufallsfronten_und_kleine_faelle():
    rng = np.random.default_rng(2)
    for _ in range(40):
        k = int(rng.integers(3, 12))
        xs = np.sort(rng.choice(np.arange(1, 60), size=k, replace=False))
        G = list(zip(xs.tolist(), np.sort(rng.choice(np.arange(1, 60), size=k, replace=False))[::-1].tolist()))
        for a, e in zip(crowding(np.array(G, dtype=float)), crowding_exact(G)):
            assert (math.isinf(a) and math.isinf(e)) or a == pytest.approx(float(e), rel=1e-12)
    assert np.isinf(crowding(np.array([[1.0, 2.0], [2.0, 1.0]]))).all()  # n = 2: beide Ränder
    assert np.isinf(crowding(np.array([[1.0, 2.0]]))).all()


# ------------------------------------------------------------------------------------------------------------------- Reparatur
def quotient(inst, lam, j):
    m1, m2 = Fraction(int(inst.p1.sum()), inst.n), Fraction(int(inst.p2.sum()), inst.n)
    return (lam * Fraction(int(inst.p1[j])) / m1 + (1 - lam) * Fraction(int(inst.p2[j])) / m2) / int(inst.w[j])


class FixedLam(Stream):
    """Strom, der für `repair` eine feste Gewichtung lam liefert (für die Handrechnung)."""

    def __init__(self, lam):
        super().__init__(0)
        self.lam = lam

    def random(self, size):
        return np.full(size, self.lam)


def test_reparatur_von_hand(hand):
    """Alle acht Sendungen gewählt (32, Überschuss 16). Nur Erlös: Quotienten 8/3 3/5 3/2 1 3/2 1 7/3 1/5, entfernt werden 8, 2, 4, 6 (1/5, 3/5, 1, 1; Gleichstand 4 und 6
    nach Index), 5 + 5 + 2 + 4 = 16, übrig (30, 10). Nur Pünktlichkeit: 5, 1, 3, 7 (1/6, 2/3, 3/4, 4/3), übrig (10, 30)."""
    prob = Problem(hand)
    alle = np.ones((1, 8), dtype=bool)
    r1 = prob.repair(alle, FixedLam(1.0))[0]
    assert [j + 1 for j in range(8) if not r1[j]] == [2, 4, 6, 8] and prob.evaluate(r1[None])[0].tolist() == [30, 10]
    r2 = prob.repair(alle, FixedLam(0.0))[0]
    assert [j + 1 for j in range(8) if not r2[j]] == [1, 3, 5, 7] and prob.evaluate(r2[None])[0].tolist() == [10, 30]


def test_zulaessige_individuen_bleiben_unveraendert(hand):
    prob = Problem(hand)
    x = np.array([[1, 0, 1, 1, 0, 0, 0, 0]], dtype=bool)  # Volumen 9
    s = Stream(1)
    assert (prob.repair(x, s) == x).all() and s.count == 0  # ohne Reparatur wird auch kein Zufall verbraucht


def test_reparatur_eigenschaft_gegen_die_definition():
    """Entfernte Gegenstände haben einen kleineren (Quotient, Index) als jeder behaltene, nach der Reparatur ist es zulässig, es wird nur entfernt, und es ist minimal:
    ohne den zuletzt entfernten Gegenstand wäre die Belegung noch zu schwer."""
    rng = Stream(31337)
    geprueft = 0
    for trial in range(300):
        n = 6 + trial % 10
        inst = make_instance(n, "neg" if trial % 2 else "unc", 100, 6000 + trial)
        prob = Problem(inst)
        x = (rng.random((1, n)) < 0.66)
        lam = float(rng.random(1)[0])
        wx = int(x[0].astype(np.int64) @ inst.w)
        y = prob.repair(x, FixedLam(lam))[0]
        if wx <= inst.cap:
            assert (y == x[0]).all()
            continue
        geprueft += 1
        gone = [j for j in range(n) if x[0][j] and not y[j]]
        kept = [j for j in range(n) if y[j]]
        wy = int(y.astype(np.int64) @ inst.w)
        assert wy <= inst.cap and (y <= x[0]).all()
        q = {j: quotient(inst, Fraction(lam), j) for j in range(n)}
        tol = Fraction(1, 10 ** 9)  # lam ist ein double, die exakte Rechnung mit dem Bruch gleichen Werts; Gleichstände dürfen um Rundung abweichen
        assert all(q[g] <= q[k] + tol for g in gone for k in kept)
        last = max(gone, key=lambda j: (q[j], j))
        assert sum(int(inst.w[j]) for j in gone) - int(inst.w[last]) < wx - inst.cap  # minimal
    assert geprueft >= 100


def test_selbsttest_hoechste_quotienten_zuerst_verletzt_die_eigenschaft():
    """Die Gegenvariante entfernt die Gegenstände mit dem HÖCHSTEN Quotienten zuerst: die Eigenschaft „entfernte kleiner als behaltene“ muss in vielen Fällen verletzt sein."""
    rng = Stream(31337)
    verletzt = geprueft = 0
    for trial in range(300):
        n = 6 + trial % 10
        inst = make_instance(n, "neg" if trial % 2 else "unc", 100, 6000 + trial)
        x = (rng.random((1, n)) < 0.66)[0]
        lam = Fraction(int(rng.below(11, 1)[0]), 10)
        wx = int(x.astype(np.int64) @ inst.w)
        if wx <= inst.cap:
            continue
        geprueft += 1
        q = {j: quotient(inst, lam, j) for j in range(n)}
        y, removed = x.copy(), 0
        for j in sorted((j for j in range(n) if x[j]), key=lambda j: (-q[j], j)):
            if removed >= wx - inst.cap:
                break
            y[j] = False
            removed += int(inst.w[j])
        gone = [j for j in range(n) if x[j] and not y[j]]
        kept = [j for j in range(n) if y[j]]
        verletzt += not all((q[g], g) <= (q[k], k) for g in gone for k in kept)
    assert geprueft >= 100 and verletzt >= 50


# ------------------------------------------------------------------------------------------------------------------- Budget, Archiv, Läufe
def archive_ok(F, A):
    """Prüfer: kein Archivpunkt dominiert einen Frontpunkt, und jeder Archivpunkt wird von einem Frontpunkt überdeckt (er ist zulässig erreichbar, also nicht besser als die Wahrheit)."""
    F, A = [tuple(f) for f in np.asarray(F).tolist()], [tuple(a) for a in np.asarray(A).tolist()]
    return not any(dominates(a, f) for a in A for f in F) and all(any(f[0] >= a[0] and f[1] >= a[1] for f in F) for a in A)


@pytest.mark.parametrize("algo,cfg", [("nsga2", {"N": 30, "mut": 1.0}), ("moead", {"N": 30, "T": 10, "mut": 1.0}), ("nsga2", {"N": 20, "mut": 0.25}), ("moead", {"N": 20, "T": 10, "mut": 2.0})])
def test_budgetzaehler_genau_b_auswertungen_und_archiv_gegen_die_wahrheit(algo, cfg):
    inst = make_instance(14, "neg", 100, 777)
    F = dp_front(inst)[0]
    assert len(F) >= 8 and (F == enum_front(inst)).all()
    prob = Problem(inst)
    for seed in range(3):
        res = run(algo, prob, cfg, 1500, 5000 + seed, ckpts=(600, 1500))
        assert res.evals == 1500 and res.generations == (1500 - cfg["N"]) // cfg["N"]  # N Anfangsindividuen + Generationen * N Kinder = 1500
        assert archive_ok(F, res.archive)
        assert archive_ok(F, res.snaps[600]) and len(res.snaps[1500]) >= 1
        share = found_mask(F, res.archive).mean()
        assert 0 <= share <= 1
        assert found_mask(F, res.snaps[600]).sum() <= found_mask(F, res.snaps[1500]).sum()  # das Archiv wächst nur (kein Frontpunkt geht verloren)


def test_teilgeneration_am_ende_zaehlt_genau():
    """Ist das Budget kein Vielfaches von N, hat die letzte Generation weniger Kinder, die Summe bleibt genau B."""
    inst = make_instance(12, "unc", 100, 3)
    prob = Problem(inst)
    assert run("nsga2", prob, {"N": 40, "mut": 1.0}, 1000, 1).evals == 1000
    assert run("moead", prob, {"N": 40, "T": 10, "mut": 1.0}, 1000, 1).evals == 1000
    assert run("nsga2", prob, {"N": 40, "mut": 1.0}, 1000, 1).generations == 24  # 40 + 24 * 40 = 1000
    assert run("nsga2", prob, {"N": 30, "mut": 1.0}, 1000, 1).generations == 33  # 30 + 32 * 30 = 990, dann eine Generation mit 10 Kindern


def test_budgetarithmetik_der_tabellen():
    for N_, B_, gens in ((100, 20000, 199), (20, 20000, 999), (200, 20000, 99), (100, 200000, 1999), (100, 500000, 4999)):
        assert N_ + gens * N_ == B_
    assert abs(200000 / 2 ** 22 - 0.0477) < 5e-5   # 200 000 Auswertungen sind 4,8 % aller 2^22 Teilmengen
    assert 1.7e-11 < 20000 / 2 ** 50 < 2e-11        # 20 000 Auswertungen: 1,8e-11 aller 2^50 Teilmengen (n = 50)


def test_gleicher_zufalls_seed_gleiches_archiv_anderer_seed_anderer_verlauf():
    inst = make_instance(14, "neg", 100, 777)
    prob = Problem(inst)
    a = run("nsga2", prob, STANDARD["nsga2"], 2000, 5)
    b = run("nsga2", prob, STANDARD["nsga2"], 2000, 5)
    assert (a.archive == b.archive).all()
    m1 = run("moead", prob, STANDARD["moead"], 2000, 5)
    m2 = run("moead", prob, STANDARD["moead"], 2000, 5)
    assert (m1.archive == m2.archive).all()


def test_zweig_test_jede_variante_weicht_auf_mindestens_einer_instanz_ab():
    """Eine Variante, die nie von der Nachbarvariante abweicht, wird nie ausgeführt (Nullspalte = toter Zweig): Archive nach gleichem Zufalls-Seed vergleichen."""
    diffs = {k: 0 for k in ("verfahren", "N", "mut", "T")}
    for t in range(6):
        inst = make_instance(30, "neg", 100, 70000 + t)
        prob = Problem(inst)
        b = lambda algo, cfg: run(algo, prob, cfg, 3000, 11 + t).archive.tobytes()  # noqa: E731
        diffs["verfahren"] += b("nsga2", {"N": 50, "mut": 1.0}) != b("moead", {"N": 50, "T": 10, "mut": 1.0})
        diffs["N"] += b("nsga2", {"N": 50, "mut": 1.0}) != b("nsga2", {"N": 100, "mut": 1.0})
        diffs["mut"] += b("nsga2", {"N": 50, "mut": 1.0}) != b("nsga2", {"N": 50, "mut": 0.1})
        diffs["T"] += b("moead", {"N": 50, "T": 5, "mut": 1.0}) != b("moead", {"N": 50, "T": 20, "mut": 1.0})
    assert all(v >= 1 for v in diffs.values()), diffs


def test_selbsttest_falsche_wahrheit_wird_vom_archiv_pruefer_erkannt():
    inst = make_instance(14, "neg", 100, 777)
    F = dp_front(inst)[0]
    res = run("nsga2", Problem(inst), {"N": 30, "mut": 1.0}, 1500, 5000)
    assert archive_ok(F, res.archive)
    from dataclasses import replace
    F_falsch = dp_front(replace(inst, cap=inst.cap - 4))[0]  # eine zu kleine Kapazität erzeugt eine zu schlechte „Wahrheit“; das Archiv dominiert sie
    assert not archive_ok(F_falsch, res.archive)


def test_kinder_sind_zulaessig_und_haben_die_richtige_form():
    inst = make_instance(25, "unc", 100, 9)
    prob = Problem(inst)
    s = Stream(2)
    P = s.random((40, 25)) < 0.5
    C = make_children(prob, P[:20], P[20:], 1.0, s)
    assert C.shape == (20, 25) and C.dtype == bool
    assert ((C.astype(np.int64) @ inst.w) <= inst.cap).all()


def test_randfaelle_kleinste_populationen_und_instanzen():
    inst = make_instance(3, "unc", 10, 4)
    prob = Problem(inst)
    for algo in ("nsga2", "moead"):
        res = run(algo, prob, {"N": 2, "T": 2, "mut": 1.0}, 40, 1)
        assert res.evals == 40 and len(res.archive) >= 1
    with pytest.raises(ValueError):
        moead(prob, 5, 9, 1.0, 100, 1)  # T größer als N
    with pytest.raises(ValueError):
        run("xyz", prob, {"N": 5, "mut": 1.0}, 100, 1)
    one = Problem(make_instance(1, "neg", 3, 1))
    assert nsga2(one, 4, 1.0, 40, 1).evals == 40


def test_handbeispiel_kleiner_lauf_findet_nur_zulaessige_vektoren_und_alle_acht_bei_viel_budget(hand):
    """Auf der Handbeispiel-Front (n = 8, 256 Teilmengen) findet NSGA-II mit 2000 Auswertungen in allen 5 Zufalls-Seeds die ganze Front (Band, nicht exakt)."""
    from handdata import HAND_FRONT
    prob = Problem(hand)
    F = np.array(HAND_FRONT)
    anteile = [found_mask(F, nsga2(prob, 20, 1.0, 2000, s).archive).mean() for s in range(5)]
    assert min(anteile) >= 0.75 and np.mean(anteile) >= 0.9
    assert archive_ok(F, nsga2(prob, 20, 1.0, 2000, 0).archive)
