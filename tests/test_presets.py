"""Voreinstellungen: jede liegt in den Reglergrenzen, nennt jeden Regler (oder meint den Standard), zeigt, was ihr Name sagt, und mindestens eine ist ein Fall ohne Wirkung."""

import pytest

import egv_constants as C
import egv_live as L
import egv_presets as P


def test_jedes_preset_liegt_in_den_reglergrenzen_und_ist_eindeutig():
    assert len(C.PRESETS) == len(set(C.PRESETS))
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.SETTING_SPECS), name  # jedes Preset setzt JEDEN Regler
        for key, value in preset.items():
            spec = P.SETTING_SPECS[key]
            if spec.choices is not None:
                assert value in spec.choices, (name, key)
            if spec.lo is not None:
                assert spec.lo <= value <= spec.hi, (name, key)
        assert name in C.PRESET_HELP


def test_presets_unterscheiden_sich_paarweise():
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


def test_presets_zeigen_was_ihr_name_sagt():
    p = C.PRESETS
    assert p["Mehr Budget: 200 000 Auswertungen"]["budget_select"] == 200000 and p["Lange Front: gegenläufig, Werte bis 100"]["budget_select"] == 20000
    assert p["MOEA/D statt NSGA-II"]["algo_select"] == "moead" and p["Lange Front: gegenläufig, Werte bis 100"]["algo_select"] == "nsga2"
    assert p["Kleine Instanz: n = 20"]["n_slider"] == 20 and p["Kleine Instanz: n = 20"]["variant_select"] == "standard"
    assert p["Standardfall: unkorreliert, 20 000 Auswertungen"]["family_select"] == "unc_100" and p["Lange Front: gegenläufig, Werte bis 100"]["family_select"] == "neg_100"
    assert next(iter(p)).startswith("Standardfall")


def test_standard_preset_ist_der_standard_der_regler():
    erster = next(iter(C.PRESETS.values()))
    assert all(erster[k] == spec.default for k, spec in P.SETTING_SPECS.items())


def test_preset_namen_enthalten_keine_verbotenen_woerter():
    for name in C.PRESETS:
        assert not any(w in name for w in ("trägt", "Schwanz", "geplant"))


def test_alle_preset_laeufe_passen_in_die_zeitgrenze_nach_der_regel_laeufe_mal_sekunden():
    """Die Regel `allowed_runs` kürzt nie unter einen Lauf und nie über die gewünschte Zahl."""
    assert L.allowed_runs(5, 0.13) == 5 and L.allowed_runs(10, 4.0) == 2 and L.allowed_runs(5, 100.0) == 1 and L.allowed_runs(1, 0.0) == 1
    for r in range(1, 11):
        for s in (0.05, 0.5, 2.0, 9.0):
            k = L.allowed_runs(r, s)
            assert 1 <= k <= r and (k == 1 or k * s <= C.LIVE_LIMIT_SEC)


@pytest.mark.parametrize("budget", C.BUDGETS)
def test_budgets_sind_vielfache_der_live_populationsgroessen_20_50_100_200(budget):
    """So endet jeder Lauf mit Standard- und abgestimmter Einstellung (N bis 200) in vollen Generationen; N = 400 gibt es nur im Abstimmraster mit Budget 20 000."""
    assert all(budget % N == 0 for N in (20, 50, 100, 200))


def test_budgets_aufsteigend_und_standard_enthalten():
    assert list(C.BUDGETS) == sorted(C.BUDGETS) and C.DEFAULT_BUDGET in C.BUDGETS
    assert P.SETTING_SPECS["budget_select"].default == C.DEFAULT_BUDGET


def _preset_lauf(name):
    v = C.PRESETS[name]
    s = L.Settings(v["family_select"], v["n_slider"], v["algo_select"], v["variant_select"], v["budget_select"], v["runs_slider"], v["seed_input"], v["runseed_input"])
    inst = L.instance_of(s)
    truth = L.compute_truth(inst)
    runs = L.allowed_runs(s.runs, L.seconds_per_run(s.family_key, s.algo, s.variant, s.budget) * s.n / 50)
    return truth, L.run_live(inst, truth, s.algo, L.config_for(s.family_key, s.algo, s.variant), s.budget, runs, s.runseed)


def test_preset_hilfetexte_stimmen_mit_den_gerechneten_faellen():
    """Jede Aussage der Hilfetexte ist an der Rechnung des Presets nachprüfbar: mehr Budget findet mehr, MOEA/D weniger und langsamer, die kleine Instanz hat nichts zu verfehlen."""
    lang_t, lang = _preset_lauf("Lange Front: gegenläufig, Werte bis 100")
    _, mehr = _preset_lauf("Mehr Budget: 200 000 Auswertungen")
    _, moead = _preset_lauf("MOEA/D statt NSGA-II")
    klein_t, klein = _preset_lauf("Kleine Instanz: n = 20")
    std_t, std = _preset_lauf("Standardfall: unkorreliert, 20 000 Auswertungen")
    assert len(lang_t.F) > len(std_t.F)                                   # „die Front hat deutlich mehr Punkte“
    assert mehr.shares.mean() > lang.shares.mean() > moead.shares.mean()   # mehr Budget findet mehr; MOEA/D im Mittel weniger
    assert lang.shares.mean() - moead.shares.mean() < lang.shares.max() - lang.shares.min()  # „nur wenig unter NSGA-II (weniger als die Streuung der Läufe)“
    assert moead.seconds.mean() > 2 * lang.seconds.mean()                  # „braucht je Lauf deutlich länger“
    assert not mehr.masks.all(axis=1).any()                                # „die ganze Front liegt trotzdem selten im Archiv“: hier in keinem Lauf
    assert (klein.shares == 1.0).all() and klein.masks.all()               # Fall ohne Wirkung: nichts fehlt
