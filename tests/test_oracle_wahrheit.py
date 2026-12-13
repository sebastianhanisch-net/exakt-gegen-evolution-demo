"""Orakel der Wahrheit: die Front gegen unabhängige Wege (Aufzählung in reinem Python, ε-Constraint mit HiGHS), „unterstützt“ gegen die Definition (LP über alle Gewichte
und rationales Gewichtsraster), Hypervolumen gegen Zellenzählung, DP gegen Aufzählung. Selbsttests: absichtlich falsche Verfahren müssen auffallen."""

from fractions import Fraction

import numpy as np
import pytest

from handdata import HAND_FRONT, HAND_P1, HAND_P2, HAND_SUPPORTED, HAND_W, brute_front
from egv_data import Instance, make_instance
from egv_truth import dp_front, enum_front, found_mask, group_masks, hypervolume, nd_filter, reference_points, supported_mask

scipy_opt = pytest.importorskip("scipy.optimize")
from scipy.optimize import Bounds, LinearConstraint, linprog, milp  # noqa: E402


def as_tuples(F):
    return [tuple(map(int, f)) for f in F]


# ------------------------------------------------------------------------------------------------------------------- Handbeispiel
def test_handbeispiel_front_aufzaehlung_dp_und_reines_python(hand):
    assert as_tuples(enum_front(hand)) == HAND_FRONT
    F, counts = dp_front(hand)
    assert as_tuples(F) == HAND_FRONT
    assert brute_front(hand) == HAND_FRONT
    assert len(HAND_FRONT) == 8


def test_handbeispiel_zulaessige_teilmengen_und_gleiche_vektoren(hand):
    """136 von 256 Teilmengen sind zulässig; neun Teilmengen erreichen die acht Frontvektoren ((14, 26) zweimal)."""
    feasible, hits = 0, {}
    for mask in range(256):
        w = sum(HAND_W[j] for j in range(8) if mask >> j & 1)
        if w > 16:
            continue
        feasible += 1
        v = (sum(HAND_P1[j] for j in range(8) if mask >> j & 1), sum(HAND_P2[j] for j in range(8) if mask >> j & 1))
        if v in HAND_FRONT:
            hits[v] = hits.get(v, 0) + 1
    assert feasible == 136
    assert sum(hits.values()) == 9 and hits[(14, 26)] == 2 and sum(1 for v in hits.values() if v == 1) == 7


def test_handbeispiel_dp_zustaende_je_gegenstand(hand):
    assert dp_front(hand)[1] == [2, 4, 8, 14, 21, 32, 36, 45]  # Spitze 45 von 256 Teilmengen


def test_handbeispiel_unterstuetzt_nur_drei_von_acht(hand):
    F = enum_front(hand)
    assert {tuple(map(int, f)) for f, s in zip(F, supported_mask(F)) if s} == HAND_SUPPORTED
    assert int((~supported_mask(F)).sum()) == 5  # 5 von 8 = 0,625 nicht unterstützt


def lp_supported(F, q):
    """Definition per LP: maximiere t mit lam . (f - q) <= 0 für alle f der Front, lam_k >= t, lam1 + lam2 = 1. Unterstützt genau dann, wenn t* > 0."""
    A_ub = [[float(f[0] - q[0]), float(f[1] - q[1]), 0.0] for f in F] + [[-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]]
    r = linprog([0.0, 0.0, -1.0], A_ub=A_ub, b_ub=[0.0] * len(A_ub), A_eq=[[1.0, 1.0, 0.0]], b_eq=[1.0], bounds=[(0, 1)] * 3, method="highs")
    return r.status == 0 and -r.fun > 1e-9


def test_unterstuetzt_gegen_die_definition_lp_und_gewichtsraster(hand):
    F = enum_front(hand)
    lp = {tuple(map(int, q)) for q in F if lp_supported(F, q)}
    assert lp == HAND_SUPPORTED
    reached = set()
    for a in range(1, 1000):
        lam = Fraction(a, 1000)
        val = {tuple(map(int, f)): lam * int(f[0]) + (1 - lam) * int(f[1]) for f in F}
        top = max(val.values())
        reached |= {f for f, v in val.items() if v == top}
    assert reached == HAND_SUPPORTED  # die Gewichtssumme findet 3 von 8
    # Handrechnung der Gleichstände: (27, 22) gegen (10, 30) bei lam1 = 8/25, gegen (30, 10) bei lam1 = 4/5
    assert Fraction(8, 25) * 27 + (1 - Fraction(8, 25)) * 22 == Fraction(8, 25) * 10 + (1 - Fraction(8, 25)) * 30
    assert Fraction(4, 5) * 27 + (1 - Fraction(4, 5)) * 22 == Fraction(4, 5) * 30 + (1 - Fraction(4, 5)) * 10


@pytest.mark.parametrize("seed", range(12))
def test_unterstuetzt_hueelle_gleich_lp_auf_zufallsfronten(seed):
    inst = make_instance(12 + seed % 3, "neg" if seed % 2 else "unc", 100, 3300 + seed)
    F = enum_front(inst)
    sup = {tuple(map(int, q)) for q, s in zip(F, supported_mask(F)) if s}
    assert sup == {tuple(map(int, q)) for q in F if lp_supported(F, q)}


# ------------------------------------------------------------------------------------------------------------------- ε-Constraint (zweites Verfahren)
def milp_max(inst, c, extra_rows):
    A = np.array([inst.w] + [r for r, _ in extra_rows], dtype=float)
    lo = np.array([-np.inf] + [v for _, v in extra_rows])
    hi = np.array([inst.cap] + [np.inf] * len(extra_rows), dtype=float)
    return milp(-np.array(c, float), constraints=LinearConstraint(A, lo, hi), integrality=np.ones(inst.n), bounds=Bounds(0, 1), options={"mip_rel_gap": 0.0})


def eps_front(inst):
    """ε-Constraint, lexikographisch zweistufig: max f1 unter f2 >= ε, dann max f2 bei festem f1; nächstes ε = f2 + 1. Zählt die Löser-Aufrufe."""
    pts, calls, eps = [], 0, 0
    while True:
        r = milp_max(inst, inst.p1, [(inst.p2, eps)] if eps > 0 else [])
        calls += 1
        if r.status != 0:  # 2 = unzulässig: kein weiterer Punkt; alles andere wäre kein Beweis
            assert r.status == 2, r.status
            break
        v1 = int(round(-r.fun))
        r2 = milp_max(inst, inst.p2, [(inst.p1, v1)] + ([(inst.p2, eps)] if eps > 0 else []))
        calls += 1
        assert r2.status == 0
        x2 = np.rint(r2.x)
        pt = (int(inst.p1 @ x2), int(inst.p2 @ x2))
        assert pt[0] == v1
        pts.append(pt)
        eps = pt[1] + 1
    return sorted(pts), calls


def test_epsilon_constraint_gleich_aufzaehlung_im_handbeispiel(hand):
    pts, calls = eps_front(hand)
    assert pts == HAND_FRONT
    assert calls == 2 * len(HAND_FRONT) + 1 == 17  # 2P + 1 Löser-Aufrufe (zwei Stufen je Punkt, ein Abschlussaufruf „unzulässig“)


@pytest.mark.parametrize("seed", range(10))
def test_epsilon_constraint_gleich_dp_auf_zufallsinstanzen(seed):
    inst = make_instance(16 + seed, "neg" if seed % 2 else "unc", (10, 100)[seed % 3 == 0], 4400 + seed)
    assert eps_front(inst)[0] == as_tuples(dp_front(inst)[0])


# ------------------------------------------------------------------------------------------------------------------- DP gegen Aufzählung
def test_dp_gleich_aufzaehlung_gleich_reinem_python_auf_60_zufallsinstanzen():
    for trial in range(60):
        n = 8 + trial % 6
        inst = make_instance(n, "neg" if trial % 2 else "unc", (10, 100)[trial % 3 == 0], 1000 + trial)
        a, b = as_tuples(enum_front(inst)), as_tuples(dp_front(inst)[0])
        assert a == b, trial
        if n <= 11:
            assert a == brute_front(inst), trial


def dp_ohne_gewicht(inst):
    """Absichtlich falsche DP: beim Streichen wird das Gewicht ignoriert (zu aggressiv). Muss von der Orakelprüfung erkannt werden."""
    st = {(0, 0, 0)}
    for i in range(inst.n):
        st |= {(w + int(inst.w[i]), a + int(inst.p1[i]), b + int(inst.p2[i])) for w, a, b in st if w + int(inst.w[i]) <= inst.cap}
        keep = {tuple(p) for p in nd_filter([s[1] for s in st], [s[2] for s in st]).tolist()}
        st = {s for s in st if (s[1], s[2]) in keep}
    return nd_filter([s[1] for s in st], [s[2] for s in st])


def test_selbsttest_falsche_dominanz_wird_erkannt():
    n_falsch = sum(as_tuples(dp_ohne_gewicht(make_instance(10, "neg", 10, 2000 + t))) != as_tuples(enum_front(make_instance(10, "neg", 10, 2000 + t))) for t in range(30))
    assert n_falsch >= 1


def test_dp_speichergrenze_meldet_statt_zu_rechnen():
    with pytest.raises(MemoryError):
        dp_front(make_instance(40, "neg", 100, 1), max_states=50)


def test_aufzaehlung_nur_bis_n_20():
    with pytest.raises(ValueError):
        enum_front(make_instance(21, "unc", 100, 1))


# ------------------------------------------------------------------------------------------------------------------- Hypervolumen
def hv_cells(points, ref):
    """Hypervolumen als Zählung der Einheitszellen (anderer Rechenweg als die Streifenformel)."""
    pts = [tuple(map(int, p)) for p in points]
    cnt = 0
    for x in range(int(ref[0]) + 1, max(p[0] for p in pts) + 1):
        for y in range(int(ref[1]) + 1, max(p[1] for p in pts) + 1):
            cnt += any(p[0] >= x and p[1] >= y for p in pts)
    return cnt


def test_hypervolumen_formel_gleich_zellenzaehlung_und_handwerte():
    F = HAND_FRONT
    ref = (9, 9)  # Nadir (10, 10) - 1
    assert hypervolume(np.array(F), ref) == hv_cells(F, ref) == 279
    drei_innere_fehlen = [f for f in F if f not in [(14, 26), (16, 25), (28, 13)]]
    beide_raender_fehlen = [f for f in F if f not in [(10, 30), (30, 10)]]
    assert hypervolume(np.array(drei_innere_fehlen), ref) == hv_cells(drei_innere_fehlen, ref) == 269   # 269/279 = 0,964 bei 5 von 8 gefunden
    assert hypervolume(np.array(beide_raender_fehlen), ref) == hv_cells(beide_raender_fehlen, ref) == 275  # 275/279 = 0,986 bei 6 von 8 gefunden
    far = (-11, -11)  # Nadir - 1 - 1,0 Spannweite (20 je Achse)
    assert hypervolume(np.array(F), far) == hv_cells(F, far) == 1519
    assert hypervolume(np.array(drei_innere_fehlen), far) == 1509 and hypervolume(np.array(beide_raender_fehlen), far) == 1435
    # der ferne Referenzpunkt kehrt die Rangfolge der beiden Mengen um (nah 0,986 gegen 0,964, fern 0,945 gegen 0,993)
    assert Fraction(275, 279) > Fraction(269, 279) and Fraction(1435, 1519) < Fraction(1509, 1519)


def test_rangumkehr_im_kleinen_mehr_punkte_aber_kleinere_flaeche():
    ref = (9, 9)
    f_set = [(13, 28), (14, 26), (16, 25), (19, 23), (28, 13)]  # 5 von 8 gefunden
    g_set = [(10, 30), (13, 28), (27, 22), (30, 10)]            # 4 von 8 gefunden
    assert len(f_set) > len(g_set) and hypervolume(np.array(g_set), ref) > hypervolume(np.array(f_set), ref)


def test_gerade_mit_elf_punkten_fehlende_innere_punkte_senken_das_hypervolumen_sichtbar():
    line = [(10 * i, 100 - 10 * i) for i in range(11)]
    miss = [p for i, p in enumerate(line) if i not in (3, 5, 7)]
    r = Fraction(hypervolume(np.array(miss), (-1, -1)), hypervolume(np.array(line), (-1, -1)))
    assert hypervolume(np.array(line), (-1, -1)) == hv_cells(line, (-1, -1)) and float(r) < 0.94  # 3 von 11 fehlen, hier ist das Verhältnis sichtbar niedriger


def test_referenzpunkte_nadir_ist_spaltenminimum_der_front_nicht_der_zulaessigen_menge(hand):
    F = enum_front(hand)
    refs = reference_points(F)
    assert refs["nadir"] == (9.0, 9.0)  # Front-Nadir (10, 10) minus 1; die leere Menge hätte (0, 0)
    assert refs["fern10"] == (-11.0, -11.0) and refs["fern01"] == (7.0, 7.0)  # Spannweite 20 je Achse


def test_gruppen_und_gefunden_maske(hand):
    F = enum_front(hand)
    g = group_masks(F)
    assert g["randpunkte"].tolist() == [True] + [False] * 6 + [True]
    assert g["drittel1"].sum() + g["drittel2"].sum() + g["drittel3"].sum() == 8
    assert (g["unterstuetzt"] | g["nicht_unterstuetzt"]).all() and not (g["unterstuetzt"] & g["nicht_unterstuetzt"]).any()
    m = found_mask(F, np.array([(10, 30), (14, 26), (99, 1)]))
    assert m.tolist() == [True, False, True, False, False, False, False, False]
