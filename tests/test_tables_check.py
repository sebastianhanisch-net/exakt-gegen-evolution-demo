"""Eingefrorene Tabelle gegen Neu-Rechnen: die erste Instanz der kleinsten Zelle wird mit dem Erzeuger neu gemessen. Frontgröße exakt (ganzzahlig, plattformfest),
Anteil gefundener Punkte als Band (letztes Bit der Gleitkommarechnung kann auf anderen Plattformen Gleichstände anders brechen: DEMO-PLAYBOOK, Linux-CI)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

import egv_tables as T

ROOT = Path(__file__).resolve().parent.parent


def _generator():
    spec = importlib.util.spec_from_file_location("egv_make_tables", ROOT / "tools" / "egv_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["egv_make_tables"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_erste_instanz_der_zelle_neg_100_30_neu_gerechnet_stimmt_mit_der_datei_ueberein():
    g = _generator()
    c = ("neg", 100, 30)
    key = g.cell_key(c)
    t = g.instance_truth(*c, 40000)
    assert len(t[0]) == T.tables()["s1"]["cells"][key]["P"][0]
    cfg = T.tables()["s1"]["cells"][key]["cfg"]["nsga2"]["abgestimmt"]
    r = g.cell_instance_metrics("nsga2", cfg, c[0], c[1], c[2], 0, t[:4], g.MEAS_SEEDS)
    alt = T.tables()["s1"]["cells"][key]["algos"]["nsga2"]["abgestimmt"]["share"][0]
    assert abs(r["share"] - alt) <= 0.05, (r["share"], alt)  # Band; auf derselben Plattform stimmt es meist auf alle Stellen
    assert 0 < r["share"] <= 1 and np.isfinite(r["sec"])


def test_erzeuger_check_meldet_keine_abweichung_oder_nur_im_band():
    g = _generator()
    msgs = g.check("s1", 1)
    assert all("Frontgröße" not in m for m in msgs), msgs  # eine Abweichung der Frontgröße wäre ein Fehler, keine Rundung


def test_erzeuger_check_findet_eine_absichtlich_veraenderte_datei():
    """Selbsttest: wird der Anteil der Datei verändert, meldet die Prüfung eine Abweichung."""
    g = _generator()
    tab = g.load()
    tab["s1"]["cells"]["neg_100_30"]["algos"]["nsga2"]["abgestimmt"]["share"][0] += 0.25
    original = g.load
    g.load = lambda: tab
    try:
        assert any("Anteil Instanz 0" in m for m in g.check("s1", 1))
    finally:
        g.load = original
