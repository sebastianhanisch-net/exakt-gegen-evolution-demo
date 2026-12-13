"""Randfälle der Kerneinheiten: n = 1 und 2, nichts passt, alles passt, gleiche Vektoren, leere Archive, Grenzen inklusive."""

import numpy as np
import pytest

from egv_data import Instance, make_instance
from egv_evo import Problem, nsga2, run
from egv_truth import dp_front, enum_front, found_mask, group_masks, hypervolume, nd_filter, reference_points, supported_mask


def inst_of(w, p1, p2, cap):
    return Instance(np.array(w, dtype=np.int64), np.array(p1, dtype=np.int64), np.array(p2, dtype=np.int64), cap, "unc", 10, 0)


def test_nichts_passt_front_ist_der_leere_vektor():
    inst = inst_of([5, 6], [3, 4], [2, 1], 4)
    assert dp_front(inst)[0].tolist() == enum_front(inst).tolist() == [[0, 0]]


def test_alles_passt_front_ist_ein_punkt_die_summe():
    inst = inst_of([1, 2, 3], [3, 4, 5], [6, 5, 4], 100)
    assert dp_front(inst)[0].tolist() == [[12, 15]] == enum_front(inst).tolist()


def test_ein_gegenstand_genau_an_der_kapazitaet_passt_inklusive():
    inst = inst_of([4], [3], [2], 4)
    assert dp_front(inst)[0].tolist() == [[3, 2]]
    assert dp_front(inst_of([4], [3], [2], 3))[0].tolist() == [[0, 0]]


def test_gleiche_vektoren_zaehlen_einmal_und_dominieren_sich_nicht():
    assert nd_filter([5, 5, 3], [2, 2, 4]).tolist() == [[3, 4], [5, 2]]
    assert nd_filter([], []).shape == (0, 2)
    assert nd_filter([4, 4], [1, 3]).tolist() == [[4, 3]]  # gleiches f1: nur das größere f2


def test_hypervolumen_leer_ein_punkt_und_gleichstand():
    assert hypervolume(np.zeros((0, 2)), (0, 0)) == 0
    assert hypervolume(np.array([[3, 4]]), (0, 0)) == 12 and hypervolume(np.array([[3, 4], [3, 4]]), (0, 0)) == 12
    assert hypervolume(np.array([[3, 4], [1, 1]]), (0, 0)) == 12  # dominierter Punkt trägt nichts bei


def test_einpunkt_front_gruppen_und_referenzpunkte():
    F = np.array([[7, 7]])
    g = group_masks(F)
    assert g["randpunkte"].tolist() == [True] and supported_mask(F).tolist() == [True]
    r = reference_points(F)
    assert r["nadir"] == (6.0, 6.0) and r["fern10"] == (6.0, 6.0)  # Spannweite 0: alle drei Referenzpunkte fallen zusammen


def test_zwei_punkt_front_beide_unterstuetzt_und_randpunkte():
    F = np.array([[1, 9], [9, 1]])
    assert supported_mask(F).tolist() == [True, True] and group_masks(F)["randpunkte"].tolist() == [True, True]


def test_gefunden_leeres_archiv_und_fremde_vektoren():
    F = np.array([[1, 9], [9, 1]])
    assert found_mask(F, np.zeros((0, 2), dtype=np.int64)).tolist() == [False, False]
    assert found_mask(F, np.array([[1, 9], [5, 5]])).tolist() == [True, False]


def test_evolution_auf_instanz_ohne_zulaessige_nichtleere_ladung():
    inst = inst_of([5, 6, 7], [3, 4, 5], [2, 1, 3], 4)
    res = nsga2(Problem(inst), 10, 1.0, 100, 1)
    assert res.evals == 100 and res.archive.tolist() == [[0, 0]]


def test_budget_kleiner_als_population_wird_abgelehnt_und_gleich_n_gezaehlt():
    inst = make_instance(10, "unc", 10, 1)
    for algo, cfg in (("nsga2", {"N": 20, "mut": 1.0}), ("moead", {"N": 20, "T": 5, "mut": 1.0})):
        with pytest.raises(ValueError):
            run(algo, Problem(inst), cfg, 19, 1)
        res = run(algo, Problem(inst), cfg, 20, 1)  # genau die Anfangspopulation: null Generationen
        assert res.evals == 20 and res.generations == 0


@pytest.mark.parametrize("n", [1, 2, 3])
def test_kleinste_instanzen_dp_gleich_aufzaehlung(n):
    for s in range(10):
        inst = make_instance(n, "neg", 3, s)
        assert dp_front(inst)[0].tolist() == enum_front(inst).tolist()
