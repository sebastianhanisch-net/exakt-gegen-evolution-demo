"""Statistik gegen Handwerte (gepaart: Differenzen 1 bis 5, Mittel 3, Standardfehler wurzel(0,5), z = 3 wurzel(2)) und Verdikte als reine Funktionen: jeder Zweig, Randfälle, Wortlaut."""

import math
import re

import pytest

import egv_verdict as V
from egv_stats import de, format_range, mean_se, n_discordant, n_positive, paired
from egv_tables import _ranks_avg, spearman


def test_gepaarte_statistik_von_hand():
    m, se, z = paired([1, 2, 3, 4, 5])
    assert m == 3 and se == pytest.approx(math.sqrt(0.5)) and z == pytest.approx(3 * math.sqrt(2))  # Standardabweichung wurzel(2,5), geteilt durch wurzel(5)
    assert mean_se([4.0]) == (4.0, pytest.approx(float("nan"), nan_ok=True))
    assert math.isnan(mean_se([])[0]) and mean_se([1, float("nan"), 3])[0] == 2.0
    assert paired([0, 0, 0]) == (0.0, 0.0, 0.0) and paired([2, 2, 2])[2] == math.inf


def test_zaehlungen_und_formatierung():
    assert n_discordant([1, -1, 0.5, 2], [1, 1, -0.5, 0]) == 3  # Vorzeichen: (+,+) gleich, (-,+) anders, (+,-) anders, (+,0) anders
    assert n_positive([1, 0, -1, 2]) == 2 and de(0.5) == "0,50" and de(12.345, 1) == "12,3" and format_range(0.5, 0.81) == "0,50 bis 0,81"


def test_raenge_mit_gleichstaenden_und_spearman_von_hand():
    assert _ranks_avg([10, 20, 20, 30]).tolist() == [1.0, 2.5, 2.5, 4.0]
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0) and spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)  # 1 - 6 * 4 / (5 * 24)


def test_formatierung_der_zahlen_in_verdikten():
    assert V.pct(0.1234) == "12,3 %" and V.pct(1.0, 0) == "100 %"
    assert V.thousands(20000) == "20 000" and V.thousands(500) == "500" and V.thousands(1234567) == "1 234 567"  # geschütztes Leerzeichen: kein Umbruch in der Zahl
    assert V.secs(1.234) == "1,23 s"


# ------------------------------------------------------------------------------------------------------------------- Verdikte
def test_verdict_found_drei_zweige_und_gleicher_text_fuer_gleiche_eingaben():
    k1, t1 = V.verdict_found("nsga2", 20000, 0.995, 0.002, 30, 8, 10, 0.05, 0.13)
    k2, t2 = V.verdict_found("nsga2", 20000, 0.85, 0.02, 30, 0, 10, 0.05, 0.13)
    k3, t3 = V.verdict_found("moead", 20000, 0.5, 0.05, 118, 0, 5, 0.16, 0.45)
    assert (k1, k2, k3) == ("success", "info", "warning")
    assert "weniger als 1 %" in t1 and "99,5 %" in t1 and "8 von 10" in t1 and "NSGA-II" in t1
    assert "MOEA/D" in t3 and "118" in t3 and "0,16 s" in t3 and "0,45 s" in t3
    assert V.verdict_found("nsga2", 20000, 0.995, 0.002, 30, 8, 10, 0.05, 0.13) == (k1, t1)


def test_verdict_found_grenzen_und_einzelpunkt_und_ein_lauf():
    assert V.verdict_found("nsga2", 1000, 0.99, 0.0, 10, 1, 1, 0.1, 0.1)[0] == "success"
    assert V.verdict_found("nsga2", 1000, 0.9899, 0.0, 10, 1, 1, 0.1, 0.1)[0] == "info"
    assert V.verdict_found("nsga2", 1000, 0.8, 0.0, 10, 1, 1, 0.1, 0.1)[0] == "info" and V.verdict_found("nsga2", 1000, 0.7999, 0.0, 10, 1, 1, 0.1, 0.1)[0] == "warning"
    k, t = V.verdict_found("nsga2", 1000, 1.0, float("nan"), 1, 5, 5, 0.1, 0.1)
    assert k == "success" and "einzigen Frontpunkts" in t and "Standardfehler" not in t


def test_verdict_where_zweige():
    k, t = V.verdict_where({"randpunkte": (0.0, 2), "mitte": (0.0, 5), "unterstuetzt": (0.0, 4), "nicht_unterstuetzt": (0.0, 3)}, 5)
    assert k == "success" and "fehlt kein Frontpunkt" in t
    k, t = V.verdict_where({"randpunkte": (0.1, 2), "mitte": (0.3, 5), "unterstuetzt": (0.05, 4), "nicht_unterstuetzt": (0.4, 3)}, 5)
    assert k == "info" and "seltener als die Mitte" in t and "keine allgemeine" not in t and "allgemeine Aussage" in t
    k, t = V.verdict_where({"randpunkte": (0.5, 2), "mitte": (0.3, 5), "unterstuetzt": (None, 0), "nicht_unterstuetzt": (0.4, 3)}, 3)
    assert "häufiger als die Mitte" in t and "unterstützte Punkte" not in t.replace("nicht unterstützte Punkte", "")  # leere Gruppe wird nicht genannt
    k, t = V.verdict_where({"randpunkte": (None, 0), "mitte": (None, 0)}, 2)
    assert k == "success"


def test_verdict_support_und_hv_zweige():
    assert "kein Unterschied" in V.verdict_support(0.01, 0.02, "nsga2", "A")[1]
    assert "häufiger" in V.verdict_support(0.1, 0.02, "nsga2", "A")[1] and "seltener" in V.verdict_support(-0.1, 0.02, "moead", "A")[1]
    k, t = V.verdict_hv(-0.01, 0.002, 0.03, 0.005, 6, 20)
    assert k == "warning" and "verschiedene Vorzeichen" in t and "6 von 20" in t
    k, t = V.verdict_hv(0.01, 0.01, 0.03, 0.005, 2, 20)
    assert k == "info" and "schwächer" in t and "nicht schwächer" not in t
    assert "nicht schwächer" in V.verdict_hv(0.03, 0.005, 0.03, 0.005, 2, 20)[1]


def test_verdict_budget_zweige():
    k, t = V.verdict_budget([(20000, 0.5), (200000, 0.7)], 0.1)
    assert "50,0 %" in t and "70,0 %" in t and "10 %" in t and "fast nichts" not in t
    assert "fast nichts" in V.verdict_budget([(20000, 0.5), (200000, 0.502)])[1]
    assert "liegt die ganze Front" not in V.verdict_budget([(20000, 0.5), (200000, 0.7)])[1]


def test_verdict_population_und_kosten_und_stufe():
    assert "kein Unterschied" in V.verdict_population(2.0, 0.01, 0.02, "nsga2")[1] and "2,00-Fachen" in V.verdict_population(2.0, 0.01, 0.02, "nsga2")[1]
    assert "Standardfehler)" in V.verdict_population(None, 0.1, 0.01, "moead")[1] and "Raster" not in V.verdict_population(None, 0.1, 0.01, "moead")[1]
    assert V.first_level({1: 0.5, 2: 0.9, 3: 1.0}, 0.9) == 2 and V.first_level({1: 0.5}, 0.9) is None
    k, t = V.verdict_cost(0.5, {20000: 1.0, 100000: 5.0}, {20000: 0.5, 100000: 0.95}, 0.9, 1, 50)
    assert k == "info" and "Maßstab (a)" in t and "Maßstab (b)" in t and "Die DP ist dann schneller" in t and "Anteil dann 95,0 %" in t and "n = 50" in t
    k, t = V.verdict_cost(5.0, {20000: 1.0, 100000: 2.0}, {20000: 0.5, 100000: 0.95}, 0.9, 5)
    assert "früher" in t and "im Mittel über die Läufe" in t
    k, t = V.verdict_cost(0.5, {20000: 1.0, 100000: 5.0}, {20000: 0.5, 100000: 0.6})
    assert k == "success" and "nicht erreicht" in t and "60,0 %" in t


def test_verdict_select_zweige():
    assert V.verdict_select("Regel", None, 4, 1, 10)[0] == "warning"
    k, t = V.verdict_select("Regel", 4, 4, 5, 20)
    assert k == "success" and "Faktor 1,00" in t
    k, t = V.verdict_select("Regel", 9, 4, 2, 20)
    assert k == "info" and "Faktor 2,25" in t and "20 Punkten" in t


def test_verdikte_neue_tabellen():
    k, t = V.verdict_algos("Z", 0.1, 0.01, 10.0, 18, 20, "Standard")
    assert "NSGA-II findet" in t and "18 von 20" in t
    assert "MOEA/D findet" in V.verdict_algos("Z", -0.1, 0.01, -10.0, 2, 20, "Standard")[1]
    assert "kein Unterschied" in V.verdict_algos("Z", 0.01, 0.01, 1.0, 11, 20, "Standard")[1]
    k, t = V.verdict_cells([("A", 0.5, 30.0), ("B", 0.9, 5.0)], "nsga2", "abgestimmt")
    assert "50,0 % (A" in t and "90,0 % (B" in t and "vier Zellen" in t
    assert "Nadir − 1" in V.verdict_ref(-0.01, 0.0, "x")[1] and "0,0100" not in V.verdict_ref(0.0, 0.0, "x")[1][:3]
    assert "bis" in V.verdict_big(100, "neg", 20000, 0.4, 0.5, 0.45, 8, 1.0, 2.0, (3.0, 4.0))[1]
    k, t = V.verdict_dp_times([("neg", 50, 0.1, 0.2, 0.13, 0.2), ("neg", 70, 0.8, 0.9, float("nan"), float("nan"))])
    assert "n = 70: DP 0,80 bis 0,90 s." in t and "n = 50: DP 0,10 bis 0,20 s, NSGA-II" in t
    assert "Rangkorrelation" in V.verdict_spearman(0.5, -0.1, 1, 2.0, 1.1)[1]


def test_alle_verdikte_ohne_verbotene_woerter():
    texts = [V.verdict_found("nsga2", 20000, 0.5, 0.01, 30, 0, 10, 0.1, 0.2)[1], V.verdict_where({"randpunkte": (0.1, 2), "mitte": (0.3, 5)}, 5)[1], V.verdict_hv(-0.01, 0.002, 0.03, 0.005, 6, 20)[1],
             V.verdict_cost(0.5, {20000: 1.0, 100000: 5.0}, {20000: 0.5, 100000: 0.95})[1], V.verdict_select("Regel", 9, 4, 2, 20)[1]]
    for t in texts:
        for verboten in ("trägt", "tragen", "Schwanz", "läuft lokal", "geplant"):
            assert verboten not in t
        assert not re.search(r"\d\.\d", t), "Dezimalpunkt statt Komma"
