"""Auswahl aus der Front: gierige Intervall-Überdeckung gegen Brute Force (Definition), geschlossene Formel der Geraden, Randfälle der Rundung, konstruierte Gegenfälle."""

import itertools
import math

import numpy as np
import pytest

from egv_data import make_instance
from egv_select import (arc_selection, cover_error_scaled, first_k, is_cover, k_formula_line, k_opt, line_front, optimal_selection, rank_selection, ranges, segment_cv)
from egv_truth import dp_front, enum_front, nd_filter
from handdata import HAND_FRONT

HF = np.array(HAND_FRONT)


def k_opt_brute(F, pct):
    """Definition: kleinstes k, für das irgendeine Auswahl von k Frontpunkten alle überdeckt (Aufzählung aller Auswahlen)."""
    P = len(F)
    for k in range(1, P + 1):
        for idx in itertools.combinations(range(P), k):
            if is_cover(F, idx, pct):
                return k
    return P


@pytest.mark.parametrize("pct,expected", [(10, 4), (20, 2), (30, 2), (50, 1)])
def test_handbeispiel_front_k_opt_von_hand_und_brute_force(pct, expected):
    assert k_opt(HF, pct) == k_opt_brute(HF, pct) == expected


def test_handbeispiel_ueberdeckungsfehler_von_hand():
    """Spannweiten 20 und 20. Auswahl {(10,30), (27,22), (30,10)}: Fehler = kleinster Wert über die Auswahl von max((f1 - s1)/20, (f2 - s2)/20). Von Hand: (13,28) 0,15,
    (14,26) 0,20 (von (10,30): 4/20 und -4/20; von (27,22): -13/20 und 4/20), (16,25) 0,15, (19,23) 0,05, (28,13) 0,05; der größte Fehler ist 0,20."""
    num, den = cover_error_scaled(HF, [0, 5, 7])
    assert num == 4 * 20 and den == 400  # 80/400 = 0,20
    assert is_cover(HF, [0, 5, 7], 20) and not is_cover(HF, [0, 5, 7], 19)


def test_gierige_ueberdeckung_gleich_brute_force_auf_zufallsfronten_und_selbsttest():
    n_unterschied = n_pruef = 0
    for trial in range(25):
        inst = make_instance(12, "neg" if trial % 2 else "unc", 100, 3000 + trial)
        F = enum_front(inst)
        if not 4 <= len(F) <= 14:
            continue
        for pct in (5, 10, 20, 35):
            n_pruef += 1
            kb = k_opt_brute(F, pct)
            assert k_opt(F, pct) == kb
            assert is_cover(F, optimal_selection(F, pct), pct)
            n_unterschied += len(optimal_selection(F, pct, first=True)) != kb
    assert n_pruef >= 30 and n_unterschied >= 1  # Selbsttest: die schlechte Variante (erstes statt weitestes Intervall) weicht ab


def test_gerade_geschlossene_formel_und_randfall_der_rundung():
    for m in (101, 500, 501):
        for pct in (1, 2, 5):
            assert k_opt(line_front(m), pct) == k_formula_line(m, pct)
    assert (k_formula_line(101, 1), k_formula_line(101, 2), k_formula_line(101, 5)) == (34, 21, 10)
    assert k_formula_line(500, 1) == 56 and k_formula_line(501, 1) == 46  # 4,99 gegen 5,00 Schritte je Seite


def test_gerade_gleichmaessig_hoechstens_einen_mehr_und_gegenfall_bei_zwei_prozent():
    L = line_front(101)
    rang = [first_k(L, p, "rang") for p in (1, 2, 5)]
    bogen = [first_k(L, p, "bogen") for p in (1, 2, 5)]
    assert rang == bogen == [35, 21, 11]
    opt = [k_formula_line(101, p) for p in (1, 2, 5)]
    assert opt == [34, 21, 10] and all(o <= r <= o + 1 for o, r in zip(opt, rang))
    assert rang[1] == opt[1] == 21  # Gegenfall: bei 2 % beide gleich, Faktor 1,00


def test_viertelkreis_101_punkte_optimum_und_gleichmaessig():
    C = nd_filter([int(round(10000 * math.sin(math.pi / 2 * i / 100))) for i in range(101)], [int(round(10000 * math.cos(math.pi / 2 * i / 100))) for i in range(101)])
    assert len(C) == 101
    opt = [k_opt(C, p) for p in (1, 2, 5)]
    rang = [first_k(C, p, "rang") for p in (1, 2, 5)]
    assert opt == [45, 19, 8] and rang == [95, 33, 13]  # der Viertelkreis ist konstruiert, kein Rucksack


def test_regeln_geben_sortierte_eindeutige_indizes_mit_randpunkten():
    idx = rank_selection(8, 3)
    assert idx == [0, 4, 7] and rank_selection(8, 8) == list(range(8)) and rank_selection(5, 1) == [0]
    a = arc_selection(HF, 4)
    assert a == sorted(set(a)) and a[0] == 0 and a[-1] == len(HF) - 1


def test_ein_punkt_front_und_entartete_faelle():
    F1 = np.array([[5, 5]])
    assert k_opt(F1, 1) == 1 and optimal_selection(F1, 5) == [0] and first_k(F1, 1, "rang") == 1
    assert optimal_selection(np.zeros((0, 2), dtype=np.int64), 5) == []
    F2 = np.array([[1, 9], [9, 1]])
    assert k_opt(F2, 1) == 2 and k_opt(F2, 100) == 1  # bei ε = 100 % überdeckt ein Randpunkt den anderen


def test_regel_kann_epsilon_nie_erreichen_bogenlaenge():
    """Bogenlängenregel: für eine Front, deren Punkte sich zu Haufen drängen, liefert die Sollpositions-Wahl doppelte Punkte; first_k meldet None, wenn kein k reicht."""
    F = np.array([(0, 100), (1, 99), (2, 98), (3, 97), (4, 96), (100, 0)])
    assert first_k(F, 1, "rang") is not None
    assert first_k(F, 1, "bogen") in (None, 6, 5, 4, 3)  # Ergebnis ist entweder None oder ein k <= P: keine Ausnahme, kein Absturz


def test_segment_cv_gerade_ist_null_und_unregelmaessig_ist_positiv():
    assert segment_cv(line_front(20)) == pytest.approx(0.0)
    assert segment_cv(np.array([(0, 10), (1, 9), (9, 1), (10, 0)])) > 0.5


def test_dp_fronten_geben_monotone_k_opt():
    for t in range(4):
        F = dp_front(make_instance(30, "neg", 100, 80000 + t))[0]
        ks = [k_opt(F, p) for p in (1, 2, 5, 10)]
        assert ks == sorted(ks, reverse=True) and ranges(F)[0] > 0
