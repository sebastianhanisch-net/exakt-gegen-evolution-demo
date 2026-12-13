"""Live-Schicht ohne Streamlit: Handbeispiel-Hypervolumen, Auswahlansicht, Gruppen fehlender Punkte, Zeitregel, Instanz aus den Reglern."""

import numpy as np
import pytest

import egv_constants as C
import egv_live as L
from egv_data import make_instance
from egv_truth import dp_front
from handdata import HAND_FRONT


def test_handbeispiel_hypervolumen_in_der_app_gleich_handwerte():
    ex = L.hand_hv_example()
    a, b = ex["sets"]["drei innere Punkte fehlen"], ex["sets"]["beide Randpunkte fehlen"]
    assert ex["P"] == 8 and a["gefunden"] == 5 and b["gefunden"] == 6
    assert a["hv"]["nadir"] == (269, 279) and b["hv"]["nadir"] == (275, 279)
    assert a["hv"]["fern10"] == (1509, 1519) and b["hv"]["fern10"] == (1435, 1519)


def test_handbeispiel_front_der_app():
    F, _ = dp_front(L.hand_instance())
    assert [tuple(map(int, f)) for f in F] == HAND_FRONT


def test_instanz_aus_den_reglern_ist_die_der_familie():
    s = L.Settings("neg_10", 25, seed=123)
    inst = L.instance_of(s)
    ref = make_instance(25, "neg", 10, 123)
    assert (inst.w == ref.w).all() and (inst.p1 == ref.p1).all() and (inst.p2 == ref.p2).all() and inst.cap == ref.cap
    assert (L.instance_of(s, 1).p1 != inst.p1).any()  # Versatz des Seeds gibt eine andere Instanz


@pytest.mark.parametrize("fam", C.FAMILY_KEYS)
def test_zeitregel_und_schaetzung_sind_positiv_und_wachsen_mit_dem_budget(fam):
    for algo in ("nsga2", "moead"):
        for variant in ("abgestimmt", "standard"):
            t = [L.seconds_per_run(fam, algo, variant, b) for b in C.BUDGETS]
            assert all(x > 0 for x in t) and t == sorted(t)


def test_gruppen_fehlender_punkte_und_found_fraction(hand):
    truth = L.compute_truth(hand)
    masks = np.array([[True] * 8, [True, False, True, True, False, True, True, True]])
    runs = L.LiveRuns(masks, masks.mean(axis=1), np.array([0.1, 0.1]), {}, {}, 100)
    g = L.where_missing(truth, runs)
    assert g["randpunkte"] == (0.0, 2) and g["unterstuetzt"][1] == 3 and g["nicht_unterstuetzt"][1] == 5
    assert g["nicht_unterstuetzt"][0] == pytest.approx(2 / 10)  # 2 fehlende von 5 Punkten in einem von 2 Läufen
    assert L.front_found_fraction(runs).tolist() == [1, 0.5, 1, 1, 0.5, 1, 1, 1]


def test_auswahlansicht_optimum_und_regeln(hand):
    F, _ = dp_front(hand)
    assert L.selection_view(F, 20, "optimal")["k"] == 2 and L.selection_view(F, 10, "optimal")["k"] == 4
    sv = L.selection_view(F, 20, "rang")
    assert sv["k_opt"] == 2 and sv["k"] >= 2 and len(sv["idx"]) == sv["k"]
    assert L.selection_view(F, 50, "bogen")["k"] >= 1


def test_live_lauf_ist_deterministisch_und_zaehlt_das_budget(hand):
    truth = L.compute_truth(hand)
    r1 = L.run_live(hand, truth, "nsga2", {"N": 20, "mut": 1.0}, 1000, 3, 7)
    r2 = L.run_live(hand, truth, "nsga2", {"N": 20, "mut": 1.0}, 1000, 3, 7)
    assert (r1.masks == r2.masks).all() and r1.evals == 1000 and r1.masks.shape == (3, 8)
    assert all(0 < v[k] <= 1 for v in r1.hv.values() for k in range(3))
    r3 = L.run_live(hand, truth, "moead", {"N": 20, "T": 5, "mut": 1.0}, 1000, 2, 7, runseed_offset=1)
    assert r3.masks.shape == (2, 8)


def test_populationsgroesse_als_vielfaches_der_frontgroesse_ist_begrenzt():
    assert L.pop_population(0.5, 40) == 20 and L.pop_population(4.0, 200) == 400 and L.pop_population(0.5, 2) == 4 and L.pop_population(1.0, 100) == 100
