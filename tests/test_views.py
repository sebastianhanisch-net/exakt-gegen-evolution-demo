"""Oberfläche mit AppTest: Standardansicht, jedes Preset (mit unabhängiger Gegenprüfung der Frontgröße), jede Ansicht der Experimente, Randwerte aller Regler, Permalink."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import egv_constants as C
import egv_live as L
import egv_presets as P
import egv_verdict as V
from egv_truth import dp_front

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def fresh() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def metrics(at) -> dict:
    return {m.label: m.value for m in at.metric}


def texts(at) -> str:
    return "\n".join([m.value for m in at.markdown] + [i.value for i in at.info] + [s.value for s in at.success] + [w.value for w in at.warning] + [c.value for c in at.caption])


def test_standardansicht_zeigt_front_anteil_und_kernfrage():
    at = fresh()
    m = metrics(at)
    s = L.Settings()
    assert m["Frontpunkte (exakt, DP)"] == str(len(dp_front(L.instance_of(s))[0]))  # unabhängige Gegenprüfung der Frontgröße
    assert m["Läufe mit ganzer Front"].endswith(f"von {C.DEFAULT_RUNS}") and "%" in m["Anteil gefundener Punkte"]
    assert "Kernfrage" in texts(at) and f"Bei {V.thousands(C.DEFAULT_BUDGET)} Auswertungen findet NSGA-II" in texts(at)
    assert [h.value for h in at.subheader if h.value.startswith("🔬")] and any("Wo die Annahmen enden" in h.value for h in at.subheader)
    assert any("Mathematische Formulierung" in e.label for e in at.expander)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_zeigt_was_sein_name_sagt(name):
    at = fresh()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    v = C.PRESETS[name]
    s = L.Settings(v["family_select"], v["n_slider"], v["algo_select"], v["variant_select"], v["budget_select"], v["runs_slider"], v["seed_input"], v["runseed_input"])
    assert metrics(at)["Frontpunkte (exakt, DP)"] == str(len(dp_front(L.instance_of(s))[0]))
    kern = f"Bei {V.thousands(v['budget_select'])} Auswertungen findet {C.ALGO_LABELS[v['algo_select']]}"  # das Verdikt nennt Budget und Verfahren des Presets
    assert kern in texts(at), kern
    assert at.sidebar.slider(key="n_slider").value == v["n_slider"]


def test_zeitgrenze_kuerzt_laeufe_und_sagt_es():
    at = fresh()
    at.sidebar.select_slider(key="budget_select").set_value(200000)
    at.sidebar.slider(key="runs_slider").set_value(10)
    at.sidebar.radio(key="algo_select").set_value("moead").run()
    assert not at.exception
    assert any("Zeitgrenze" in i.value for i in at.info)
    assert metrics(at)["Läufe mit ganzer Front"].split(" von ")[1] != "10"


@pytest.mark.parametrize("fam", C.FAMILY_KEYS)
@pytest.mark.parametrize("algo", list(C.ALGO_LABELS))
@pytest.mark.parametrize("variant", list(C.VARIANT_LABELS))
def test_alle_kombinationen_von_familie_verfahren_einstellung_bei_kleinem_n(fam, algo, variant):
    at = fresh()
    at.sidebar.selectbox(key="family_select").set_value(fam)
    at.sidebar.slider(key="n_slider").set_value(20)
    at.sidebar.radio(key="algo_select").set_value(algo)
    at.sidebar.radio(key="variant_select").set_value(variant)
    at.sidebar.select_slider(key="budget_select").set_value(2000)
    at.sidebar.slider(key="runs_slider").set_value(2).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert metrics(at)["Läufe mit ganzer Front"].endswith("von 2")


@pytest.mark.parametrize("key,value", [("n_slider", C.N_MIN), ("n_slider", C.N_MAX), ("runs_slider", C.RUNS_MIN), ("runs_slider", C.RUNS_MAX), ("seed_input", 0), ("seed_input", C.SEED_MAX),
                                       ("runseed_input", 0), ("runseed_input", C.SEED_MAX), ("budget_select", C.BUDGETS[0]), ("budget_select", C.BUDGETS[-1])])
def test_randwerte_der_regler(key, value):
    at = fresh()
    widget = next(w for art in ("slider", "number_input", "select_slider") for w in getattr(at.sidebar, art) if w.key == key)
    widget.set_value(value).run()
    assert not at.exception, [str(e) for e in at.exception]


def test_ein_lauf_hat_keinen_standardfehler_und_zeigt_es():
    at = fresh()
    at.sidebar.slider(key="runs_slider").set_value(1).run()
    assert not at.exception and metrics(at)["Anteil gefundener Punkte"] and "ein Lauf" in str([m.delta for m in at.metric])


@pytest.mark.parametrize("key,werte", [("e1_algo", ["nsga2", "moead"]), ("e1_var", ["abgestimmt", "standard"]), ("e1_cell", list(C.CELLS)), ("e3_cell", list(C.CELLS)),
                                       ("e3_ref", list(C.REF_LABELS)), ("e4_cell", list(C.CELLS)), ("e6_pct", [1, 2, 5, 10]), ("e6_rule", ["rang", "bogen"])])
def test_jede_ansicht_der_experimente(key, werte):
    at = fresh()
    for w in werte:
        widget = next(x for art in ("radio", "selectbox") for x in getattr(at, art) if x.key == key)
        widget.set_value(w).run()
        assert not at.exception, (key, w, [str(e) for e in at.exception])


def test_e2_auswahl_jeder_zelle_und_jedes_verfahrens():
    at = fresh()
    for sel in at.selectbox:
        if sel.key == "e2_sel":
            for i in range(len(sel.options)):
                sel.select_index(i).run()
                assert not at.exception, [str(e) for e in at.exception]
            return
    raise AssertionError("e2_sel fehlt")


def test_e4_raster_button_und_verdikt():
    at = fresh()
    next(b for b in at.button if b.key == "e4_go").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert any("Mittlere Frontgröße der 2 Instanzen" in i.value for i in at.info)
    at.sidebar.slider(key="n_slider").set_value(30).run()  # geänderte Einstellung: altes Ergebnis wird nicht mehr gezeigt
    assert not any("Mittlere Frontgröße der 2 Instanzen" in i.value for i in at.info) and any("neu rechnen" in c.value for c in at.caption)


@pytest.mark.parametrize("n", [C.E5_N_MIN, 30])
def test_e5_kosten_button_und_verdikt(n):
    at = fresh()
    next(s for s in at.slider if s.key == "e5_n").set_value(n).run()
    next(b for b in at.button if b.key == "e5_go").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    t = texts(at)
    assert "Maßstab (a)" in t and "Maßstab (b)" in t and f"Gilt für n = {n}" in t


def test_permalink_begrenzt_und_ignoriert_ungueltiges():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["n"] = "9999"
    at.query_params["runs"] = "abc"
    at.query_params["fam"] = "gibtsnicht"
    at.query_params["b"] = "12345"
    at.query_params["algo"] = "moead"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.slider(key="n_slider").value == C.N_MAX
    assert at.sidebar.slider(key="runs_slider").value == C.DEFAULT_RUNS
    assert at.sidebar.selectbox(key="family_select").value == "unc_100"
    assert at.sidebar.select_slider(key="budget_select").value == C.DEFAULT_BUDGET
    assert at.sidebar.radio(key="algo_select").value == "moead"


def test_permalink_spiegelt_die_konfiguration():
    at = fresh()
    at.sidebar.slider(key="n_slider").set_value(33).run()
    assert at.query_params["n"] == ["33"] or at.query_params["n"] == "33"


def test_regler_schluessel_und_specs_sind_konsistent():
    assert set(P.PRESET_KEYS) == set(P.SETTING_SPECS)
    urls = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(urls) == len(set(urls))
