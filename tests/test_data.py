"""Instanzerzeuger: Familienmerkmale, Wertebereiche, Kapazität, Zufalls-Seed-Treue, Zulässigkeitsprüfer."""

import numpy as np
import pytest

from egv_data import FAMILIES, W_MAX, is_feasible, make_instance, objectives


def test_gleicher_zufalls_seed_gleiche_instanz_anderer_seed_andere():
    a, b, c = make_instance(30, "neg", 100, 5), make_instance(30, "neg", 100, 5), make_instance(30, "neg", 100, 6)
    assert (a.w == b.w).all() and (a.p1 == b.p1).all() and (a.p2 == b.p2).all() and a.cap == b.cap
    assert not (a.p1 == c.p1).all()


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("R", [3, 10, 100])
def test_wertebereiche_und_kapazitaet(family, R):
    inst = make_instance(200, family, R, 11)
    assert inst.w.min() >= 1 and inst.w.max() <= W_MAX == 20
    assert inst.p1.min() >= 1 and inst.p1.max() <= R and inst.p2.min() >= 1 and inst.p2.max() <= R
    assert inst.cap == int(inst.w.sum()) // 2


def test_familienmerkmale_an_grossen_instanzen():
    corr = {f: np.corrcoef(make_instance(3000, f, 100, 1).p1, make_instance(3000, f, 100, 1).p2)[0, 1] for f in FAMILIES}
    assert abs(corr["unc"]) < 0.06      # unkorreliert
    assert corr["neg"] < -0.9           # gegenläufig mit Rauschen k = 10
    assert corr["pos"] > 0.9            # gleichläufig


def test_rauschbreite_der_gegenlaeufigen_familie_ist_k_gleich_R_durch_10():
    inst = make_instance(3000, "neg", 100, 2)
    r = inst.p2 - (101 - inst.p1)
    inner = (inst.p1 > 10) & (inst.p1 < 91)  # weg von den Rändern, wo geklemmt wird
    assert r[inner].min() >= -10 and r[inner].max() <= 10 and r[inner].min() == -10 and r[inner].max() == 10


def test_ungueltige_eingaben():
    with pytest.raises(ValueError):
        make_instance(10, "xyz", 100, 1)
    with pytest.raises(ValueError):
        make_instance(0, "unc", 100, 1)
    with pytest.raises(ValueError):
        make_instance(5, "unc", 0, 1)


def test_kleinste_instanzen():
    inst = make_instance(1, "neg", 3, 1)
    assert inst.n == 1 and inst.cap == int(inst.w[0]) // 2
    assert 1 <= inst.p2[0] <= 3  # R = 3: k = 0, kein Rauschen


def test_zulaessigkeitspruefer_und_ziele(hand):
    assert is_feasible(hand, [1, 0, 1, 1, 0, 0, 0, 0])        # Volumen 3 + 4 + 2 = 9
    assert not is_feasible(hand, [1] * 8)                     # Volumen 32 > 16
    assert not is_feasible(hand, [1, 0, 1])                   # falsche Länge
    assert not is_feasible(hand, [2, 0, 0, 0, 0, 0, 0, 0])    # kein 0/1-Vektor
    assert objectives(hand, [1, 0, 1, 1, 0, 0, 0, 0]) == (8 + 6 + 2, 2 + 3 + 7)
