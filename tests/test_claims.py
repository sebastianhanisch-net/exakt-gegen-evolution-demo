"""Jede Zahl der README wird aus den Rohwerten neu gerechnet (`claims_values.py`, eigene Formeln, unabhängig von `egv_tables.py`) und muss dort stehen;
umgekehrt darf die README keine Dezimalzahl nennen, die weder aus einer Rechnung noch aus der Liste der festen Einstellungen und der Plan-Erwartungen stammt."""

import json
import re
from pathlib import Path

import pytest

import egv_tables as T
from claims_values import CELLS, claims

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8").replace("−", "-")
C = claims()

# Feste Einstellungen des Aufbaus (keine Messwerte) und Zahlen aus dem Plan, die nur im Abschnitt „Befunde und Korrekturen“ als Erwartung stehen.
FEST = {"0,9", "0,25", "1,0", "0,5", "0,1", "1,5", "0,05", "0,01", "0,00", "0,0", "2,0", "0,55", "1,00", "1,45"}  # letzte drei: Handwerte der Crowding-Distanz
PLAN = {"0,799", "0,810", "0,901", "0,562", "0,693", "0,776", "0,840", "0,518", "0,52", "0,81", "0,031", "0,007", "0,0009", "0,0004", "2,6", "0,933", "80,0", "40,0", "75,0", "2,5",
        "0,43", "1,02", "1,19", "2,45", "0,9911", "0,9986"}


def tokens(text: str) -> set[str]:
    return {t.lstrip("-") for t in re.findall(r"-?\d+,\d+", text)}


def required_keys() -> list[str]:
    ks = []
    for k in C:
        if k.startswith(("P_", "share_", "se_", "miss_", "support_", "tuned_minus_std_", "ref_", "s6_", "pos_", "range_", "hv_min", "hv_max")) and not k.endswith("bogen_nie"):
            ks.append(k)
        elif k.startswith("whole_") and k.endswith("nsga2_abgestimmt"):
            ks.append(k)
        elif k.startswith(("pair_", "hvpair_", "discordant_")) and "_abgestimmt" in k and not (k.startswith("hvpair_") and False):
            ks.append(k)
        elif k in ("pair_neg_100_50_standard_diff", "pair_neg_100_50_standard_z"):
            ks.append(k)
        elif k.startswith("s2_"):
            ks.append(k)
        elif re.match(r"s(3|4)_\d+_(neg|unc)_(P|\d+_range|dp)$", k) or (k.startswith("s3_") and k.endswith("_mean")):
            ks.append(k)
        elif re.match(r"s4b_\d+_neg_\d+_range$", k):
            ks.append(k)
        elif k.startswith("s5_"):
            ks.append(k)
        elif k in ("s1_nsga2_sec", "s2_nsga2_sec_20000", "s2_nsga2_sec_200000", "s2_moead_100000_range", "s2_nsga2_whole_range", "s3_100_neg_500000_sec", "s4_150_neg_500000_sec",
                   "s4b_300_neg_500000_sec", "s5_n100_ratio_nsga2_all", "s5_n50_ratio_moead_max", "s3_20000_all_range", "pop_ratio_nsga2", "pop_ratio_moead"):
            ks.append(k)
    return ks


def _fehlt(readme: str) -> list:
    return [(k, C[k]) for k in required_keys() if C[k] not in readme]


def _fremd(readme: str) -> list:
    erlaubt = FEST | PLAN
    for v in C.values():
        erlaubt |= tokens(v)
    return sorted(tokens(readme) - erlaubt)


def test_jede_zahl_der_rechnung_steht_in_der_readme():
    fehlt = _fehlt(README)
    assert not fehlt, fehlt[:20]
    assert len(required_keys()) > 250


def test_selbsttest_eine_absichtlich_falsche_zahl_in_der_readme_wird_gefunden():
    falsch = README.replace("0,785 ± 0,014", "0,795 ± 0,014", 1)
    assert falsch != README and _tabelle_a_fehlt(falsch)  # Tabellenzeile: Wert und Standardfehler müssen zusammen stimmen
    assert "0,795" in _fremd(falsch)  # die Zahl taucht in keiner Rechnung auf


def test_readme_nennt_keine_unbelegte_dezimalzahl():
    fremd = _fremd(README)
    assert not fremd, f"Zahlen ohne Rechnung in tests/claims_values.py: {fremd}"


def test_saetze_der_readme_haengen_an_wahrheitswerten():
    assert C["mitte_seltener_alle"] == "ja" and "In allen acht Kombinationen fehlt das mittlere Drittel seltener als die Ränder" in README
    assert C["n_support_over2"] == "3" and "drei von acht Kombinationen" in README
    assert C["n_tuned_over2"] == "1" and "Nur in einer Zelle liegt NSGA-II über 2 Standardfehlern" in README
    assert C["s3_neg_keine_ganze_front"] == "ja" and "keine der 24 Läufe nach 500 000 Auswertungen" in README


def test_unterschrift_zu_experiment_1_hoechster_anteil_nicht_kleinster_unterschied():
    """Satz unter der Verdikt-Zeile von Experiment 1: die Zelle mit dem höchsten Anteil hat nicht den kleinsten gepaarten Unterschied (abgestimmt)."""
    anteil = {c: float(C[f"share_{c}_nsga2_abgestimmt"].replace(",", ".")) for c in CELLS}
    diff = {c: float(C[f"pair_{c}_abgestimmt_diff"].replace(",", ".")) for c in CELLS}
    hoechste = max(anteil, key=anteil.get)
    assert diff[hoechste] > min(diff.values())


def test_beste_einstellungen_der_readme_stehen_in_der_reihenfolge_der_zellen():
    cfg = [json.loads(C[f"cfg_{c}_nsga2"]) for c in CELLS]
    assert [x["N"] for x in cfg] == [200, 50, 200, 200] and [x["mut"] for x in cfg] == [0.25, 1.0, 0.5, 0.1]
    assert "N = 200 / 50 / 200 / 200 (Mutationsfaktor 0,25 / 1,0 / 0,5 / 0,1)" in README


def _tabelle_a_fehlt(readme: str) -> list:
    fehlt = []
    for c, label in zip(CELLS, ("unkorreliert, R = 100, n = 50", "gegenläufig, R = 10, n = 50", "gegenläufig, R = 100, n = 30", "gegenläufig, R = 100, n = 50")):
        row = next(line for line in readme.splitlines() if line.startswith(f"| {label} | {C[f'P_{c}']} |"))
        for a in ("nsga2", "moead"):
            for v in ("abgestimmt", "standard"):
                if f"{C[f'share_{c}_{a}_{v}']} ± {C[f'se_{c}_{a}_{v}']}" not in row:
                    fehlt.append((c, a, v))
        if C[f"whole_{c}_nsga2_abgestimmt"] not in row:
            fehlt.append((c, "whole"))
    return fehlt


def test_tabelle_a_zeilen_der_readme_gleich_den_rohwerten():
    assert _tabelle_a_fehlt(README) == []


def test_testzahl_der_readme_gleich_gesammelten_tests():
    import subprocess
    import sys
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run([sys.executable, "-B", "-m", "pytest", "tests", "--collect-only", "-q", "-p", "no:cacheprovider"], cwd=root, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    n = int(re.search(r"(\d+) tests? collected", out.stdout).group(1))
    assert f"Gesamt: {n} Tests." in README, n


def test_tabelle_stimmt_mit_den_auswertungsfunktionen_der_app_ueberein():
    """Die App rechnet über egv_tables, die README über claims_values: beide Wege müssen dieselben Zahlen liefern (zwei unabhängige Implementierungen)."""
    for c in CELLS:
        for a in ("nsga2", "moead"):
            for v in ("abgestimmt", "standard"):
                m, se = T.s1_stat(c, a, v)
                assert f"{m:.3f}".replace(".", ",") == C[f"share_{c}_{a}_{v}"] and f"{se:.3f}".replace(".", ",") == C[f"se_{c}_{a}_{v}"]
        m, se, z, npos, n = T.s1_paired_algos(c)
        assert (f"{m:.3f}".replace(".", ","), f"{z:.1f}".replace(".", ","), str(npos)) == (C[f"pair_{c}_abgestimmt_diff"], C[f"pair_{c}_abgestimmt_z"], C[f"pair_{c}_abgestimmt_npos"])
        assert str(T.s1_discordant(c)) == C[f"discordant_{c}_abgestimmt"]
    assert f"{T.s6_spearman('neg'):.2f}".replace(".", ",") == C["s6_neg_rho"] and f"{T.s6_spearman(None):.2f}".replace(".", ",") == C["s6_both_rho"]


@pytest.mark.parametrize("pfad", ["app.py"])
def test_app_nennt_keine_festen_messzahlen(pfad):
    """Dezimalzahlen im Quelltext der App sind Einstellungen oder Rechenregeln, keine Messwerte (die kommen aus den Tabellen)."""
    quelle = (Path(__file__).resolve().parent.parent / pfad).read_text(encoding="utf-8")
    zahlen = set(re.findall(r"\d+,\d+", quelle))
    assert zahlen <= {"0,9", "1,0", "1,5", "0,1", "0,5", "0,05"} | {"0,3", "0,1"}, sorted(zahlen)
