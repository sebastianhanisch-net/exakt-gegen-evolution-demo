"""Eingefrorene Messtabellen: Aufbau, Wertebereiche und innere Widerspruchsfreiheit (ohne Zeiten und Laufzeit-Schwellen). Einige Werte werden aus den Rohwerten neu bestimmt
(beste Einstellung = erster Höchstwert des Rasters, Frontgrößen = Zahl der Zeilen der DP auf der Instanz, Instanz-Mittel = Mittel der Läufe)."""

import json
import math

import numpy as np
import pytest

import egv_constants as C
import egv_tables as T
from egv_data import make_instance
from egv_truth import dp_front

TAB = T.tables()
GROUPS = ("unterstuetzt", "nicht_unterstuetzt", "drittel1", "drittel2", "drittel3", "mitte_nicht_unterstuetzt", "rand_nicht_unterstuetzt", "randpunkte")


def test_alle_schluessel_vorhanden():
    assert {"tune", "s1", "s2", "s3", "s4", "s5", "live", "s6", "pos"} <= set(TAB)


def test_tune_beste_einstellung_ist_erster_hoechstwert_des_rasters():
    for c in C.CELLS:
        for a, d in TAB["tune"]["cells"][c]["algos"].items():
            scores = [s["score"] for s in d["all"]]
            assert d["best"] == d["all"][int(np.argmax(scores))]["cfg"] and d["score"] == max(scores)
            assert len(d["all"]) == (25 if a == "nsga2" else 35)
            assert all(0.0 <= s <= 1.0 for s in scores)


def test_s1_aufbau_und_wertebereiche():
    for c in C.CELLS:
        cell = TAB["s1"]["cells"][c]
        assert len(cell["P"]) == 20 and min(cell["P"]) >= 1
        for a in ("nsga2", "moead"):
            for v in ("abgestimmt", "standard"):
                d = cell["algos"][a][v]
                assert len(d["share"]) == len(d["whole"]) == len(d["sec"]) == 20
                assert all(0 <= x <= 1 for x in d["share"] + d["whole"]) and all(x > 0 for x in d["sec"])
                for ref, vals in d["hv"].items():
                    assert len(vals) == 20 and all(0 < x <= 1 + 1e-9 for x in vals), (c, a, v, ref)
                for g in GROUPS:
                    assert len(d["miss"][g]) == 20 and all(x is None or 0 <= x <= 1 for x in d["miss"][g])
                # ganze Front in allen 10 Läufen bedeutet Anteil 1; ein Anteil unter 1 schließt ganze Fronten in allen Läufen aus
                assert all(not (w == 1.0 and s < 1.0 - 1e-12) for s, w in zip(d["share"], d["whole"]))
                # Randpunkte sind höchstens so oft fehlend wie ... die Gruppen decken die Front: Anteil fehlend insgesamt liegt zwischen den Gruppen-Extremen (nur wenn alle Gruppen nichtleer)
        assert cell["cfg"]["nsga2"]["abgestimmt"] == TAB["tune"]["cells"][c]["algos"]["nsga2"]["best"]
        assert cell["cfg"]["moead"]["standard"] == {"N": 100, "T": 20, "mut": 1.0}


def test_s1_frontgroessen_gegen_neue_dp_auf_den_ersten_instanzen():
    """Die Frontgröße je Instanz ist unabhängig nachrechenbar (DP, kleine Zellen)."""
    c = "neg_100_30"
    for i in range(3):
        assert len(dp_front(make_instance(30, "neg", 100, 40000 + i))[0]) == TAB["s1"]["cells"][c]["P"][i]


def test_anteil_und_fehlend_je_gruppe_sind_vereinbar():
    """Fehlender Anteil der Gruppe `randpunkte` hat nur die Werte 0, 0,5 oder 1 je Lauf, im Instanz-Mittel über 10 Läufe also Vielfache von 0,05."""
    for c in C.CELLS:
        for a in ("nsga2", "moead"):
            for x in TAB["s1"]["cells"][c]["algos"][a]["abgestimmt"]["miss"]["randpunkte"]:
                assert x is None or abs(x * 20 - round(x * 20)) < 1e-9


def test_s2_aufbau_monoton_im_budget():
    for c in C.CELLS:
        for a, cks in (("nsga2", (20000, 50000, 100000, 200000)), ("moead", (20000, 50000, 100000))):
            rows = T.s2_rows(c, a)
            assert [r[0] for r in rows] == list(cks)
            means = [r[1] for r in rows]
            assert means == sorted(means), (c, a, means)  # das Archiv wächst nur: mehr Auswertungen finden nie weniger (je Lauf, also auch im Mittel)
            assert all(0 <= r[3] <= 1 for r in rows)
            assert all(len(TAB["s2"]["cells"][c]["algos"][a]["share"][str(ck)]) == 8 for ck in cks)


def test_s2_ganze_front_nie_haeufiger_als_anteil_eins():
    for c in C.CELLS:
        for a in ("nsga2", "moead"):
            for b, m, se, whole, sec in T.s2_rows(c, a):
                assert whole <= m + 1e-9  # jeder Lauf mit ganzer Front hat Anteil 1: der Anteil der Läufe kann den mittleren Anteil gefundener Punkte nicht übersteigen


def test_s3_s4_aufbau():
    for name, ns in (("s3", (100,)), ("s4", (70, 150))):
        runs = TAB[name]["runs"]
        assert {r["n"] for r in runs} == set(ns)
        for r in runs:
            ck = sorted(map(int, r["share"]))
            assert ck == [20000, 100000, 500000]
            vals = [r["share"][str(c)] for c in ck]
            assert vals == sorted(vals) and all(0 <= v <= 1 for v in vals)
            assert r["cfg"] in ("standard", "gross") and r["dp_sec"] > 0 and r["P"] >= 1
    assert len([r for r in TAB["s3"]["runs"]]) == 2 * 6 * 2 * 2
    assert len(TAB["s4"]["runs"]) == 2 * 2 * 2 * 2


def test_s5_live_s6_pos_aufbau():
    for r in TAB["s5"]["rows"]:
        assert r["dp_sec"] > 0 and r["P"] >= 1 and r["dp_peak"] >= r["P"] - 1
    assert {(r["fam"], r["n"]) for r in TAB["s5"]["rows"]} >= {("unc", 50), ("neg", 50), ("unc", 100), ("neg", 100)}
    for c in ("unc_100_50", "neg_10_50", "neg_100_50"):
        for a in ("nsga2", "moead"):
            for v in ("abgestimmt", "standard"):
                s = TAB["live"]["sec"][c][a][v]
                assert s["20000"] > 0 and all(x > 0 for x in s.values())
    for fam in ("neg", "unc"):
        rows = TAB["s6"]["fam"][fam]
        assert len(rows) == 20
        for r in rows:
            for p in ("1", "2", "5"):
                assert 1 <= r["k_opt"][p] <= r["P"]
                if r["k_rang"][p] is not None:
                    assert r["k_opt"][p] <= r["k_rang"][p] <= r["P"]  # keine Regel unterbietet das Optimum
            assert r["k_opt"]["1"] >= r["k_opt"]["2"] >= r["k_opt"]["5"]
    assert len(TAB["pos"]["rows"]) == 20 and all(0 <= r["share"] <= 1 for r in TAB["pos"]["rows"])


def test_json_datei_ist_gueltig_und_ohne_nan():
    raw = (T.TABLES_PATH).read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    json.loads(raw)


@pytest.mark.parametrize("key", ["s1_stat", "s1_paired_algos"])
def test_auswertungsfunktionen_geben_endliche_zahlen(key):
    for c in C.CELLS:
        out = T.s1_stat(c, "nsga2", "abgestimmt") if key == "s1_stat" else T.s1_paired_algos(c)[:3]
        assert all(math.isfinite(x) for x in out)
