"""Exakt gegen Evolution: wie viel der Pareto-Front findet NSGA-II? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zwei Kriterien (Erlös, Pünktlichkeitsgewinn) beim 0/1-Rucksack mit erfundenen Daten: Die exakte Front (Nemhauser-Ullmann-DP) ist die Wahrheit;
NSGA-II und MOEA/D (eigene Fassungen) werden gegen sie gezählt. Alle Zahlen stammen aus Live-Läufen oder aus egv_tables.json (tools/egv_make_tables.py).

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import egv_constants as C
import egv_live as L
import egv_select as S
import egv_tables as T
import egv_verdict as V
import egv_visualization as VIZ
from egv_layout import dunkles_design, kopf_css
from egv_presets import bounds, init_session_state_defaults, load_permalink_settings, randomize_seed, sidebar_presets, sync_query_params
from egv_stats import de, mean_se, n_discordant, paired

st.set_page_config(page_title="Exakt gegen Evolution – Sebastian Hanisch", layout="wide")

tab = T.tables()
CELL_ORDER = list(C.CELLS)


# ------------------------------------------------------------------------------------------------------------ gecachte Rechnungen
@st.cache_data(show_spinner=False)
def _instance_truth(s: L.Settings):
    inst = L.instance_of(s)
    return inst, L.compute_truth(inst)


@st.cache_data(show_spinner=False)
def _live_runs(s: L.Settings, runs: int):
    inst, truth = _instance_truth(s)
    cfg = L.config_for(s.family_key, s.algo, s.variant)
    return L.run_live(inst, truth, s.algo, cfg, s.budget, runs, s.runseed)


@st.cache_data(show_spinner=False)
def _population_grid(s: L.Settings, mut: float):
    return L.run_population_grid(s, mut)


@st.cache_data(show_spinner=False)
def _cost(s: L.Settings, n: int):
    return L.run_cost(s, n)


def md_table(header, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pm(m, se, digits=3) -> str:
    return de(m, digits) if np.isnan(se) else f"{de(m, digits)} ± {de(se, digits)}"


# ------------------------------------------------------------------------------------------------------------ Kopf und Einführung
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Exakt gegen Evolution: wie viel der Pareto-Front findet NSGA-II?")
st.markdown(
    """
Eine Spedition wählt aus **Sendungen** (erfundene Daten) eine Ladung unter einer **Volumengrenze** und bewertet sie mit zwei Zahlen: **Erlös** und **Pünktlichkeitsgewinn**. Beide sollen groß sein, und oft
laufen sie gegeneinander (in der Demo: gegenläufige und unkorrelierte Familien). Gesucht ist die **Pareto-Front**: alle Ladungen, die in keinem der beiden Werte von einer anderen übertroffen werden, ohne im anderen schlechter zu sein.
Für diese Aufgabe lässt sich die Front **exakt** berechnen (dynamische Programmierung nach Nemhauser und Ullmann). Daneben stehen zwei **evolutionäre Verfahren**, **NSGA-II** und **MOEA/D**, die nur
Ladungen ausprobieren. Die Demo zählt, **wie viele Punkte der exakten Front die Evolution in ihrem Archiv hat**, wo die fehlenden liegen, was mehr Rechenzeit bringt und wann sich die exakte Rechnung lohnt.

Alle Daten sind erfunden; das Anwendungsbeispiel ist Ladungsplanung, die Zahlen gelten für diese Instanzfamilien und nicht darüber hinaus. Die Demo gibt keine Empfehlung für den Einsatz eines Verfahrens.
Zum Einstieg gibt es den Expander **💬 In einfachen Worten** (ohne Fachwörter). Weiter unten: **sechs Experimente**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/exakt-gegen-evolution-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lkw wird mit Sendungen beladen, und jede Beladung bringt Erlös und Pünktlichkeit. Bei zwei solchen Zielen lässt sich die vollständige Liste der guten Kompromisse (die Pareto-Front) exakt ausrechnen. Die Demo nimmt diese Liste als Wahrheit und zählt, wie viele ihrer Einträge zwei Suchverfahren der Evolution (NSGA-II und MOEA/D) in ihrem Archiv haben. So ist „wie viel fehlt“ eine Zählung und keine Schätzung. Sie zeigt außerdem, welche Einträge fehlen, was mehr Versuche bringen, wie der Anteil gefundener Einträge und das Hypervolumen (eine Fläche) verschieden urteilen und wann die exakte Rechnung die bessere Wahl ist. Alle Daten sind erfunden.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/exakt-gegen-evolution-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Exakt gegen Evolution", expanded=True):
    st.markdown(
        """
1. **Die Aufgabe.** Gegeben sind $n$ Sendungen mit Ladevolumen, Erlös und Pünktlichkeitsgewinn (ganze Zahlen) und eine Kapazität in Höhe der halben Gesamtmenge. Eine **Ladung** ist eine Auswahl von Sendungen; ihre beiden Werte sind die Summen.
2. **Die Wahrheit.** Die DP nach **Nemhauser und Ullmann (1969)** nimmt die Sendungen nacheinander auf und behält nach jedem Schritt nur die nichtdominierten Zustände (Volumen, Erlös, Pünktlichkeit). Am Ende steht die ganze Front; sie ist der Maßstab.
3. **NSGA-II** (in Anlehnung an Deb u. a. 2002) hält eine Population von höchstens $N$ Ladungen, erzeugt $N$ Kinder (**Kreuzung** und **Mutation** mit der Rate „Faktor / n“) und behält die besten $N$ nach **nichtdominiertem Rang** und **Crowding-Distanz** (Abstand zu den Nachbarn im Zielraum, Ränder zählen unendlich). Eigene Abweichung: Von Ladungen mit gleichem Zielvektor bleibt nur eine.
4. **MOEA/D** (in Anlehnung an Zhang und Li 2007) zerlegt die Aufgabe in $N$ Teilaufgaben mit je einer Gewichtung der Ziele (**Tschebyscheff-Skalarisierung**: größter gewichteter Abstand zum Idealpunkt, je Ziel durch die Spannweite des Archivs geteilt) und lässt jede Teilaufgabe überwiegend (mit Wahrscheinlichkeit 0,9) mit ihren $T$ Nachbarn Kinder tauschen, sonst mit der ganzen Population. Eigene Abweichungen: Erst entstehen alle Kinder einer Generation, dann ersetzt jedes höchstens zwei Lösungen.
5. **Gleiche Hilfen für beide.** Zu schwere Kinder werden mit derselben **Reparatur** zulässig gemacht (Sendungen mit dem kleinsten gewichteten Nutzen je Volumen fliegen zuerst raus). Beide führen ein **Archiv** aller je gesehenen nichtdominierten Ladungen; **gefunden** heißt: Der Frontpunkt steht im Archiv.
6. **Zählung in Auswertungen.** Das Budget zählt Auswertungen von Ladungen (die Anfangspopulation eingeschlossen), nicht Sekunden. Sekunden stehen getrennt daneben (Wanduhr eines belasteten Rechners).
7. **Abgestimmt oder Standard.** „Standard“: $N = 100$, Mutationsrate 1,0/n. „Abgestimmt“: beste Einstellung eines Rasters, gewählt auf **anderen Instanzen und anderen Zufalls-Seeds** als die Messung.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Instanz**")
    family_key = st.selectbox("Instanzfamilie", list(C.FAMILY_KEYS), format_func=lambda k: C.FAMILY_LABELS[k], key="family_select",
                              help="Wie Erlös und Pünktlichkeit zusammenhängen und wie groß die Werte sind: unkorreliert (unabhängig), gegenläufig (hoher Erlös, niedrige Pünktlichkeit), Werte bis 10 oder bis 100.")
    n = st.slider("Sendungen n", *bounds("n_slider"), key="n_slider", help="Anzahl der Sendungen. Bis n = 50 rechnet die exakte DP bei Werten bis 100 (lokal gemessen) in Sekundenbruchteilen.")
    seed = st.number_input("Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed)
    st.markdown("**Verfahren**")
    algo = st.radio("Verfahren", list(C.ALGO_LABELS), format_func=lambda k: C.ALGO_LABELS[k], key="algo_select", horizontal=True)
    variant = st.radio("Einstellung", list(C.VARIANT_LABELS), format_func=lambda k: C.VARIANT_LABELS[k], key="variant_select",
                       help="Abgestimmt: beste Einstellung des Rasters für die Zelle (n = 50) dieser Familie, gewählt auf anderen Instanzen und Zufalls-Seeds. Standard: N = 100, Mutationsrate 1,0/n.")
    budget = st.select_slider("Budget (Auswertungen)", list(C.BUDGETS), key="budget_select", help="Wie viele Ladungen ein Lauf insgesamt bewertet (Anfangspopulation eingeschlossen).")
    runs_req = st.slider("Läufe", *bounds("runs_slider"), key="runs_slider", help="Wie viele Läufe mit verschiedenen Zufalls-Seeds auf derselben Instanz.")
    runseed = st.number_input("Zufalls-Seed der Läufe", *bounds("runseed_input"), key="runseed_input", step=1)

sync_query_params({"family_select": family_key, "n_slider": int(n), "algo_select": algo, "variant_select": variant, "budget_select": int(budget),
                   "runs_slider": int(runs_req), "seed_input": int(seed), "runseed_input": int(runseed)})

settings = L.Settings(family_key, int(n), algo, variant, int(budget), int(runs_req), int(seed), int(runseed))
sec_each = L.seconds_per_run(family_key, algo, variant, int(budget)) * int(n) / 50
runs_eff = L.allowed_runs(int(runs_req), sec_each)

with st.spinner(f"Rechne die exakte Front (DP) und {runs_eff} Läufe ({C.ALGO_LABELS[algo]}, {V.thousands(int(budget))} Auswertungen); erwartet etwa {de(runs_eff * sec_each + 0.3, 1)} s …"):
    inst, truth = _instance_truth(settings)
    live = _live_runs(settings, runs_eff)
if runs_eff < int(runs_req):
    st.info(f"Zeitgrenze: {runs_req} Läufe zu je etwa {de(sec_each, 1)} s (lokal gemessen, Cloud nicht gemessen) überschreiten {de(C.LIVE_LIMIT_SEC, 0)} s; gerechnet werden {runs_eff} Läufe.")

F = truth.F
found_frac = L.front_found_fraction(live)
share_m, share_se = mean_se(live.shares)
n_whole = int(live.masks.all(axis=1).sum())

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Frontpunkte (exakt, DP)", f"{len(F)}", delta=f"DP {de(truth.dp_sec, 2)} s", delta_color="off")
m2.metric("Anteil gefundener Punkte", f"{de(100 * share_m, 1)} %", delta=f"± {de(100 * share_se, 1)} %-Punkte Standardfehler" if not np.isnan(share_se) else "ein Lauf", delta_color="off")
m3.metric("Läufe mit ganzer Front", f"{n_whole} von {runs_eff}", delta="Frontpunkt im Archiv: alle", delta_color="off")
m4.metric("Sekunden je Lauf", de(float(live.seconds.mean()), 2), delta=f"{V.thousands(live.evals)} Auswertungen", delta_color="off")
st.plotly_chart(VIZ.build_front(F, found_frac, truth.supported, runs_eff), width="stretch", key="main_chart")
st.caption(f"Jeder Punkt ist ein Punkt der exakten Front ({len(F)} Punkte, DP-Zustände höchstens {V.thousands(max(truth.counts))}). Farbe: in wie vielen der {runs_eff} Läufe er im Archiv liegt. "
           f"Raute: unterstützter Punkt (obere konvexe Hülle; nur solche, und Punkte auf einer Hüllenkante bei einem einzigen passenden Gewicht, findet eine Gewichtssumme). Anteil = gefundene Frontpunkte / Frontpunkte, je Lauf; Mittel ± Standardfehler über die Läufe einer Instanz.")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie viel der exakten Front findet die Evolution?")
kind, text = V.verdict_found(algo, int(budget), share_m, share_se, len(F), n_whole, runs_eff, truth.dp_sec, float(live.seconds.mean()))
getattr(st, kind)(text)

st.markdown("---")

# --- E1 ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wie viel findet die Evolution in vier Zellen?")
st.caption("Messung: je Zelle 20 Instanzen × 10 Zufalls-Seeds, 20 000 Auswertungen, beide Verfahren, abgestimmt und Standard. Anteil = gefundene Frontpunkte / Frontpunkte je Lauf, "
           "Mittel über die Zufalls-Seeds einer Instanz, dann Mittel ± Standardfehler über die 20 Instanzen. Eingefroren (egv_tables.json).")
rows = []
for c in CELL_ORDER:
    cells = []
    for a in ("nsga2", "moead"):
        for v in ("abgestimmt", "standard"):
            cells.append(pm(*T.s1_stat(c, a, v)))
    rows.append([C.CELL_LABELS[c], de(T.s1_front_mean(c), 1)] + cells + [de(100 * T.s1_whole_share(c, "nsga2"), 0) + " %"])
pos_rows = tab["pos"]["rows"]
pos_p, pos_share = float(np.mean([r["P"] for r in pos_rows])), float(np.mean([r["share"] for r in pos_rows]))
st.markdown(md_table(["Zelle", "Frontpunkte (Mittel)", "NSGA-II abgestimmt", "NSGA-II Standard", "MOEA/D abgestimmt", "MOEA/D Standard", "NSGA-II abgest.: Läufe mit ganzer Front"], rows))
st.caption(f"Gegenprobe gleichläufig (Erlös und Pünktlichkeit steigen zusammen, n = 50, Werte bis 100, NSGA-II Standard, 20 Instanzen × 10 Zufalls-Seeds): im Mittel {de(pos_p, 1)} Frontpunkte, "
           f"Anteil gefundener Punkte {de(100 * pos_share, 1)} %. Wo die Front fast aus einem Punkt besteht, gibt es nichts zu verfehlen.")
c1, c2 = st.columns(2)
e1_algo = c1.radio("Verfahren für die Verdikte", list(C.ALGO_LABELS), format_func=lambda k: C.ALGO_LABELS[k], key="e1_algo", horizontal=True)
e1_var = c2.radio("Einstellung für die Verdikte", list(C.VARIANT_LABELS), format_func=lambda k: C.VARIANT_LABELS[k], key="e1_var")
kind, text = V.verdict_cells([(C.CELL_LABELS[c], T.s1_stat(c, e1_algo, e1_var)[0], T.s1_front_mean(c)) for c in CELL_ORDER], e1_algo, "abgestimmt" if e1_var == "abgestimmt" else "Standard")
getattr(st, kind)(text)
e1_cell = st.selectbox("Zelle für den gepaarten Vergleich der Verfahren", CELL_ORDER, format_func=lambda c: C.CELL_LABELS[c], key="e1_cell")
mm, se, z, npos, ninst = T.s1_paired_algos(e1_cell, e1_var)
kind, text = V.verdict_algos(C.CELL_LABELS[e1_cell], mm, se, z, npos, ninst, "abgestimmt" if e1_var == "abgestimmt" else "Standard")
getattr(st, kind)(text)
st.caption("Die Zellen unterscheiden sich in Frontgröße und Werten, nicht nur im Verfahren; in dieser Tabelle hat die Zelle mit dem höchsten Anteil nicht den kleinsten Unterschied zwischen den Verfahren.")

st.markdown("---")

# --- E2 ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wo fehlen die Punkte?")
st.caption("Oben: die Läufe der Seitenleiste auf einer Instanz. Unten: die Messung (20 Instanzen je Zelle). Fehlend-Anteil einer Gruppe = nicht gefundene Punkte der Gruppe / Punkte der Gruppe, Mittel über die Läufe.")
kind, text = V.verdict_where(L.where_missing(truth, live), runs_eff)
getattr(st, kind)(text)
rows = []
for c in CELL_ORDER:
    for a in ("nsga2", "moead"):
        dm, dse, dz, k = T.s1_miss_diff(c, a, "nicht_unterstuetzt", "unterstuetzt")
        rm, rse, rk = T.s1_miss(c, a, "randpunkte")
        mmid, mse, mk = T.s1_miss(c, a, "drittel2")
        rows.append([C.CELL_LABELS[c], C.ALGO_LABELS[a], f"{pm(rm, rse)} ({rk})", f"{pm(mmid, mse)} ({mk})", f"{pm(dm, dse)} (z = {de(dz, 1)}; {k})"])
st.markdown(md_table(["Zelle", "Verfahren", "fehlend: beide Randpunkte (Instanzen)", "fehlend: mittleres Drittel (Instanzen)", "nicht unterstützt minus unterstützt (z; Instanzen)"], rows))
sel = st.selectbox("Verdikt zu Zelle und Verfahren", [(c, a) for c in CELL_ORDER for a in ("nsga2", "moead")], format_func=lambda t: f"{C.CELL_LABELS[t[0]]}, {C.ALGO_LABELS[t[1]]}", key="e2_sel")
dm, dse, dz, k = T.s1_miss_diff(sel[0], sel[1], "nicht_unterstuetzt", "unterstuetzt")
kind, text = V.verdict_support(dm, dse, sel[1], C.CELL_LABELS[sel[0]])
getattr(st, kind)(text + f" Gezählt über {k} Instanzen mit beiden Gruppen; abgestimmte Einstellung, 20 000 Auswertungen.")

st.markdown("---")

# --- E3 ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Anteil gefundener Punkte oder Hypervolumen?")
st.markdown(
    "Das **Hypervolumen** misst die Fläche, die eine Punktmenge im Zielraum gegenüber einem **Referenzpunkt** überdeckt (beide Ziele maximiert). Es hängt vom Referenzpunkt ab "
    "(Es geht auf Zitzler und Thiele 1998 zurück, zitiert nach Zitzler u. a. 2003. Auger u. a. 2009 zeigen für zwei Ziele, dass die Wahl des Referenzpunkts beeinflusst, welche Punktmengen das Hypervolumen am größten machen.) Hier: Verhältnis zum Hypervolumen der exakten Front."
)
hv = L.hand_hv_example()
hv_rows = [[name, f"{d['gefunden']} von {hv['P']}"] + [f"{int(d['hv'][k][0])}/{int(d['hv'][k][1])} ={de(d['hv'][k][0] / d['hv'][k][1], 3)}" for k in ("nadir", "fern10")] for name, d in hv["sets"].items()]
st.markdown(md_table(["Teilmenge der Front (Handbeispiel, 8 Sendungen)", "gefundene Punkte", "Hypervolumen-Verhältnis, Nadir − 1", "Hypervolumen-Verhältnis, Nadir − 1 − 1,0 Spannweite"], hv_rows))
a_, b_ = list(hv["sets"].values())
rank_nah = a_["hv"]["nadir"][0] / a_["hv"]["nadir"][1] > b_["hv"]["nadir"][0] / b_["hv"]["nadir"][1]
rank_fern = a_["hv"]["fern10"][0] / a_["hv"]["fern10"][1] > b_["hv"]["fern10"][0] / b_["hv"]["fern10"][1]
st.info(f"Handbeispiel: Beim nahen Referenzpunkt liegt die Menge „{list(hv['sets'])[0] if rank_nah else list(hv['sets'])[1]}“ vorn, beim fernen die Menge „{list(hv['sets'])[0] if rank_fern else list(hv['sets'])[1]}“; "
        f"gefundene Punkte: {a_['gefunden']} gegen {b_['gefunden']}. Die Rangfolge der beiden Mengen hängt hier vom Referenzpunkt ab.")
e3_cell = st.selectbox("Zelle", CELL_ORDER, format_func=lambda c: C.CELL_LABELS[c], key="e3_cell")
e3_ref = st.radio("Referenzpunkt", list(C.REF_LABELS), format_func=lambda k: C.REF_LABELS[k], key="e3_ref", horizontal=True)
d_hv = T.s1_values(e3_cell, "nsga2", "abgestimmt", f"hv:{e3_ref}") - T.s1_values(e3_cell, "moead", "abgestimmt", f"hv:{e3_ref}")
d_an = T.s1_values(e3_cell, "nsga2", "abgestimmt") - T.s1_values(e3_cell, "moead", "abgestimmt")
(m_hv, se_hv, _), (m_an, se_an, _) = paired(d_hv), paired(d_an)
kind, text = V.verdict_hv(m_hv, se_hv, m_an, se_an, n_discordant(d_an, d_hv), len(d_an))
getattr(st, kind)(text)
if e3_ref != "nadir":
    lo, hi = T.s1_hv_ref_change(e3_ref)
    kind, text = V.verdict_ref(lo, hi, C.REF_LABELS[e3_ref])
    getattr(st, kind)(text)
st.caption("Gepaart je Instanz (Instanz-Mittel über 10 Zufalls-Seeds, 20 000 Auswertungen, abgestimmte Einstellung), Differenz NSGA-II minus MOEA/D.")

st.markdown("---")

# --- E4 ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Was bringt mehr Budget, was eine andere Einstellung?")
st.markdown("**Budget.** Ein Lauf je Instanz und Zufalls-Seed mit Zwischenständen; 8 Instanzen × 5 Zufalls-Seeds, abgestimmte Einstellung. Eingefroren.")
e4_cell = st.selectbox("Zelle", CELL_ORDER, format_func=lambda c: C.CELL_LABELS[c], key="e4_cell")
series = [(C.ALGO_LABELS[a], col, [(b, m) for b, m, _, _, _ in T.s2_rows(e4_cell, a)]) for a, col in (("nsga2", C.COLOR_LINE), ("moead", C.COLOR_B))]
st.plotly_chart(VIZ.build_budget(series), width="stretch", key="budget_chart")
for a in ("nsga2", "moead"):
    r = T.s2_rows(e4_cell, a)
    kind, text = V.verdict_budget([(b, m) for b, m, _, _, _ in r], r[-1][3])
    getattr(st, kind)(f"{C.ALGO_LABELS[a]}: " + text)
st.caption("NSGA-II ist bis 200 000, MOEA/D bis 100 000 Auswertungen gemessen. Anteil = gefundene Frontpunkte / Frontpunkte; Mittel über 8 Instanzen.")

st.markdown("**Einstellung.** Tabelle der Abstimmung (4 Instanzen × 3 Zufalls-Seeds je Zelle, andere Instanzen und Zufalls-Seeds als die Messung; Rauschen des Scores nicht gemessen):")
rows = []
for c in CELL_ORDER:
    tc = tab["tune"]["cells"][c]
    pm_ = float(np.mean(tc["P"]))
    for a in ("nsga2", "moead"):
        b = tc["algos"][a]["best"]
        rows.append([C.CELL_LABELS[c], C.ALGO_LABELS[a], f"N = {b['N']}" + (f", T = {b['T']}" if "T" in b else "") + f", Mutationsfaktor {de(b['mut'], 2)}", de(b["N"] / pm_, 2), de(tc["algos"][a]["score"], 3)])
st.markdown(md_table(["Zelle", "Verfahren", "beste Einstellung im Raster", "N / mittlere Frontgröße", "Score (Anteil)"], rows))
dm, dse, dz = T.s1_variant_diff(C.FAMILY_CELL[family_key], algo)
kind, text = V.verdict_population(None, dm, dse, algo)
getattr(st, kind)(f"Zelle {C.CELL_LABELS[C.FAMILY_CELL[family_key]]}, 20 Instanzen: " + text)
st.markdown("**Live: Population als Vielfaches der Frontgröße** (NSGA-II, 20 000 Auswertungen, 2 Instanzen × 3 Zufalls-Seeds ab dem Seed der Seitenleiste, eigene Familie).")
e4_mut = st.select_slider("Mutationsfaktor (Rate = Faktor / n)", list(L.POP_MUTS), value=1.0, key="e4_mut")
est = 0.3 * 2 + (len(L.POP_FACTORS) + 1) * 2 * L.POP_SEEDS * L.seconds_per_run(family_key, "nsga2", "standard", L.POP_BUDGET) * int(n) / 50
if st.button(f"Raster rechnen (etwa {de(est, 0)} s)", key="e4_go"):
    with st.spinner(f"Rechne 2 Instanzen × {len(L.POP_FACTORS) + 1} Einstellungen × {L.POP_SEEDS} Zufalls-Seeds; erwartet etwa {de(est, 0)} s …"):
        st.session_state["e4_result"] = (settings, e4_mut, _population_grid(settings, e4_mut))
res4 = st.session_state.get("e4_result")
if res4 and res4[0] == settings and res4[1] == e4_mut:
    grid = res4[2]
    labels = [f"{de(f, 1)} × P (N = {N_})" for f, N_, _, _ in grid["rows"]]
    st.plotly_chart(VIZ.build_bars(labels, [r[2] for r in grid["rows"]], ytitle="Anteil gefundener Punkte", yrange=[0, 1.02], fmt="%{y:.3f}"), width="stretch", key="pop_chart")
    best = max(grid["rows"], key=lambda r: r[2])
    st.info(f"Mittlere Frontgröße der 2 Instanzen: {de(grid['P'], 1)}. Beste Population im Raster: {de(best[0], 1)}-fache Frontgröße (N = {best[1]}), Anteil {de(best[2], 3)}; "
            f"Standard-Einstellung (N = 100, Mutationsfaktor 1,0): {de(float(np.mean(grid['standard'])), 3)}. Zwei Instanzen: ein Hinweis, keine Messung mit Standardfehler.")
elif res4:
    st.caption("Die Einstellungen haben sich geändert: Raster neu rechnen.")

st.markdown("---")

# --- E5 ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Wann ist die exakte Rechnung billiger?")
st.markdown("**Zwei Maßstäbe, getrennt:** (a) festes Budget: Sekunden der Evolution gegen Sekunden der DP; (b) Zeit bis zur ganzen Front (DP) gegen Zeit bis zum Anteil 0,9 (Evolution, Auswertungen und Sekunden). Die DP ist hier eine eigene Python-Schleife, die Evolution rechnet mit numpy; mit einer kompilierten DP verschieben sich alle Zeitverhältnisse.")
rows = []
for fam, n_ in (("unc", 50), ("neg", 50), ("unc", 100), ("neg", 100)):
    r = T.s5_rows(fam, n_)
    if not r:
        continue
    a_lo, a_hi = T.s5_range(fam, n_, "dp_sec")
    p_lo, p_hi = T.s5_range(fam, n_, "P")
    s_lo, s_hi = T.s5_range(fam, n_, "dp_peak")
    ev = T.s5_range(fam, n_, "nsga2_sec") if "nsga2_sec" in r[0] else (float("nan"), float("nan"))
    mo = T.s5_range(fam, n_, "moead_sec") if "moead_sec" in r[0] else (float("nan"), float("nan"))
    rows.append([("unkorreliert" if fam == "unc" else "gegenläufig") + f", Werte bis 100, n = {n_}", f"{len(r)}", f"{int(p_lo)} bis {int(p_hi)}", f"{V.thousands(int(s_lo))} bis {V.thousands(int(s_hi))}",
                 f"{de(a_lo, 2)} bis {de(a_hi, 2)} s", "–" if np.isnan(ev[0]) else f"{de(ev[0], 2)} bis {de(ev[1], 2)} s", "–" if np.isnan(mo[0]) else f"{de(mo[0], 2)} bis {de(mo[1], 2)} s"])
for n_ in (70, 150):
    r = T.s5_rows("neg", n_)
    if r:
        a_lo, a_hi = T.s5_range("neg", n_, "dp_sec")
        p_lo, p_hi = T.s5_range("neg", n_, "P")
        s_lo, s_hi = T.s5_range("neg", n_, "dp_peak")
        rows.append([f"gegenläufig, Werte bis 100, n = {n_}", f"{len(r)}", f"{int(p_lo)} bis {int(p_hi)}", f"{V.thousands(int(s_lo))} bis {V.thousands(int(s_hi))}", f"{de(a_lo, 2)} bis {de(a_hi, 2)} s", "–", "–"])
st.markdown(md_table(["Familie", "Instanzen", "Frontpunkte", "DP-Zustände (Spitze)", "DP (Sekunden je Instanz)", "NSGA-II, 20 000 Auswertungen (s)", "MOEA/D, 20 000 Auswertungen (s)"], rows))
st.caption("Je Instanz ein Wert, Wanduhr auf einem belasteten Rechner (Verteilung, keine Konstante). DP-Zustände = höchste Zahl gleichzeitig gehaltener Zustände (Volumen, Erlös, Pünktlichkeit).")
s5r = [(("unkorreliert" if f == "unc" else "gegenläufig"), n_, *T.s5_range(f, n_, "dp_sec"), *(T.s5_range(f, n_, "nsga2_sec") if "nsga2_sec" in T.s5_rows(f, n_)[0] else (float("nan"), float("nan")))) for f, n_ in (("unc", 50), ("neg", 50), ("unc", 100), ("neg", 100)) if T.s5_rows(f, n_)]
kind, text = V.verdict_dp_times(s5r)
getattr(st, kind)(text)
st.markdown("**Größeres n, NSGA-II (nicht für n und Budget abgestimmt; Standard- und große Einstellung):**")
big_rows, verdicts = [], []
for tname, n_ in (("s3", 100), ("s4", 70), ("s4", 150), ("s4b", 200), ("s4b", 300)):
    if tname not in tab:
        continue
    for fam in ("neg", "unc"):
        if not T.big_runs(tname, n_, fam):
            continue
        for ck in (20000, 500000):
            lo_, hi_, mean_, se_, k_ = T.big_range(tname, n_, fam, ck)
            tlo, thi = T.big_secs(tname, n_, fam, ck)
            dlo, dhi, plo, phi = T.big_dp(tname, n_, fam)
            big_rows.append([f"{n_}", "gegenläufig" if fam == "neg" else "unkorreliert", f"{plo} bis {phi}", V.thousands(ck), f"{de(100 * lo_, 0)} % bis {de(100 * hi_, 0)} %",
                             f"{k_}", f"{de(tlo, 2 if thi < 1 else 1)} bis {de(thi, 2 if thi < 1 else 1)} s", f"{de(dlo, 1)} bis {de(dhi, 1)} s"])
if big_rows:
    st.markdown(md_table(["n", "Familie", "Frontpunkte", "Auswertungen", "Anteil gefunden (kleinster bis größter Lauf)", "Läufe", "Sekunden je Lauf", "DP je Instanz"], big_rows))
    st.caption("n = 70 und 150: 2 Instanzen × 2 Zufalls-Seeds × 2 Einstellungen; n = 100: 6 Instanzen × 2 × 2; n = 200 und 300: eine Instanz. Spanne über Läufe, kein Standardfehler; nur Hinweise.")
st.markdown("**Live: eine Instanz mit bis zu 70 Sendungen** (DP und ein NSGA-II-Lauf, abgestimmte Einstellung, mit Zwischenständen bei 20 000, 100 000 und 500 000 Auswertungen; eigene Familie und Zufalls-Seed aus der Seitenleiste).")
e5_n = st.slider("Sendungen n (nur dieses Experiment)", C.E5_N_MIN, C.E5_N_MAX, C.E5_DEFAULT_N, key="e5_n")
est5 = L.cost_seconds_estimate(family_key, int(e5_n))
if st.button(f"DP und NSGA-II rechnen (etwa {de(est5, 0)} s)", key="e5_go"):
    with st.spinner(f"Rechne DP und 500 000 Auswertungen; erwartet etwa {de(est5, 0)} s …"):
        st.session_state["e5_result"] = (settings, int(e5_n), _cost(settings, int(e5_n)))
res5 = st.session_state.get("e5_result")
if res5 and res5[0] == settings and res5[1] == int(e5_n):
    cr = res5[2]
    kind, text = V.verdict_cost(cr["dp_sec"], dict(cr["sec"]), dict(cr["share"]), 0.9, 1, cr["n"])
    getattr(st, kind)(f"Frontpunkte: {cr['P']}; DP-Zustände Spitze {V.thousands(cr['dp_peak'])}. " + text)
elif res5:
    st.caption("Die Einstellungen haben sich geändert: neu rechnen.")

st.markdown("---")

# --- E6 ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 6: Wie viele Punkte braucht eine Auswahl aus der Front?")
st.markdown(
    "Eine Entscheiderin will nicht alle Punkte sehen, sondern **k repräsentative**. Eine Auswahl **überdeckt** die Front mit ε, wenn jeder Frontpunkt von einem gewählten Punkt höchstens um ε "
    "(additiv, in Anteilen der Spannweite des jeweiligen Ziels) übertroffen wird. Das Optimum bestimmt eine gierige Überdeckung der Intervalle; verglichen werden zwei einfache Regeln "
    "(gleichmäßig nach Rang, gleichmäßig nach Bogenlänge). Gerechnet auf der exakten Front der Seitenleisten-Instanz."
)
c1, c2 = st.columns(2)
e6_pct = c1.radio("ε (Prozent der Spannweite)", [1, 2, 5, 10], key="e6_pct", horizontal=True)
e6_rule = c2.radio("Regel", ["rang", "bogen"], format_func=lambda r: {"rang": "gleichmäßig nach Rang", "bogen": "gleichmäßig nach Bogenlänge"}[r], key="e6_rule", horizontal=True)
sv = L.selection_view(F, e6_pct, e6_rule)
label = {"rang": "Gleichmäßig nach Rang", "bogen": "Gleichmäßig nach Bogenlänge"}[e6_rule]
kind, text = V.verdict_select(label, sv["k"], sv["k_opt"], e6_pct, len(F))
getattr(st, kind)(text)
st.plotly_chart(VIZ.build_selection(F, sv["idx"], sv.get("opt_idx") or None, label), width="stretch", key="select_chart")
rows = []
for fam, fl in (("neg", "gegenläufig"), ("unc", "unkorreliert")):
    for p in (1, 2, 5):
        s6 = T.s6_stats(fam, p)
        rows.append([fl, f"{p} %", de(s6["P"], 1), de(s6["k_opt"], 1), de(s6["k_rang"], 1), de(s6["k_bogen"], 1) + (f" ({s6['bogen_nie']} Fronten nie)" if s6["bogen_nie"] else ""), pm(s6["q"], s6["q_se"], 2), f"{s6['q_ueber2']}"])
st.markdown(md_table(["Familie", "ε", "Frontpunkte (Mittel)", "k optimal (Mittel)", "k nach Rang (Mittel)", "k nach Bogenlänge (Mittel)", "Faktor Rang / optimal", "Fronten mit Faktor über 2"], rows))
st.caption("Messung: 20 Fronten je Familie (n = 50, Werte bis 100), eingefroren. Faktor = k der Regel / k optimal je Front, Mittel ± Standardfehler über die 20 Fronten.")
kind, text = V.verdict_spearman(T.s6_spearman("neg"), T.s6_spearman("unc"), 1, T.s6_stats("neg", 1)["q"], T.s6_stats("unc", 1)["q"])
getattr(st, kind)(text)
st.markdown("**Gerade Front** (Punkte im gleichen Abstand): geschlossene Formel für das Optimum $k = \\lceil m / (2\\lfloor p\\,(m-1)/100 \\rfloor + 1) \\rceil$ bei $m$ Punkten und ε = p %:")
st.markdown(md_table(["Punkte m", "ε = 1 %", "ε = 2 %", "ε = 5 %"], [[str(m_)] + [str(S.k_formula_line(m_, p_)) for p_ in (1, 2, 5)] for m_ in (101, 500, 501)]))
st.caption("Randfall der Rundung: Bei 500 Punkten sind es 56, bei 501 nur 46 (ε = 1 %), weil ein Schritt genau auf die Grenze fällt.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Instanzfamilie ist ein Regler.** Gemessen sind vier Zellen: unkorreliert (Werte bis 100, n = 50), gegenläufig (Werte bis 10 und 100, n = 50) und gegenläufig (Werte bis 100, n = 30). | Andere Familien, Gewichte oder Kapazitäten sind nicht gemessen; „nicht gemessen“ heißt nicht „kein Fall“. Bei der gemessenen gleichläufigen Familie (Rauschen ±10, n = 50, R = 100, NSGA-II Standard) hat die Front im Mittel {de(pos_p, 1)} Punkte; es gibt dort fast nichts zu verfehlen. | Eigene Instanzen mit der DP prüfen |
| **Die DP liefert die Wahrheit in kurzer Zeit.** | Bei großem n und breiten Werten wächst die Zahl der DP-Zustände; die Tabelle in Experiment 5 zeigt, bis wohin gemessen ist. Die DP-Zeiten gelten für die eigene Python-Schleife; eine kompilierte DP wäre deutlich schneller. Für n ab 200 ist die Evolution nur auf einer Instanz gemessen. | Bei großem n: obere Schranken statt Wahrheit |
| **Beide Verfahren sind eigene Fassungen mit gleicher Reparatur und gleichem Archiv.** | Andere Implementierungen, Kreuzungen, Reparaturen oder Bibliotheken können andere Anteile liefern; nicht gemessen. | Abgestimmte Fremd-Implementierungen als Gegenprobe |
| **Abstimmung auf 4 Instanzen × 3 Zufalls-Seeds, 20 000 Auswertungen.** | Das Rauschen des Scores ist nicht gemessen; ein größeres Budget oder n kann eine andere Einstellung verlangen. Bei n ≥ 70 oder Budget über 20 000 sind die Einstellungen nicht abgestimmt. | Abstimmung je Budget wiederholen |
| **Anteil gefundener Punkte zählt jeden Frontpunkt gleich.** | Das Hypervolumen gewichtet Randpunkte anders und hängt vom Referenzpunkt ab (Experiment 3); beide Maße können die Verfahren verschieden ordnen. | Maß nach dem Zweck wählen |
| **Zähleinheit Auswertungen; Sekunden sind Wanduhr eines belasteten Rechners.** | Auswertungen und DP-Zustände sind verschiedene Einheiten und werden nie verrechnet; Sekunden sind Verteilungen, keine Konstanten. | – |
| **Zwei Ziele, beide maximiert.** | Drei und mehr Ziele sind nicht gemessen. | Andere Verfahren und Maße |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/exakt-gegen-evolution-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Sendungen mit Ladevolumen, Erlös und Pünktlichkeitsgewinn und eine Kapazität. Gesucht ist die Front der nicht dominierten Zielvektoren; die Demo zählt, wie viele davon im Archiv eines Evolutionsverfahrens liegen.

| Symbol | Bedeutung |
|---|---|
| $n$ | Zahl der Sendungen |
| $w_i$, $c$ | Ladevolumen der Sendung $i$, Kapazität (halbe Gesamtmenge, abgerundet) |
| $p^1_i$, $p^2_i$ | Erlös und Pünktlichkeitsgewinn der Sendung $i$ (ganze Zahlen) |
| $f_1(x)$, $f_2(x)$ | Zielwerte einer Ladung $x$ |
| $Y_N$ | Front: nicht dominierte Bildvektoren zulässiger Ladungen |
| $A$ | Archiv aller vom Verfahren gesehenen nicht dominierten Vektoren |
| $S_i$ | Menge der DP-Zustände (Volumen, Erlös, Pünktlichkeit) nach $i$ Sendungen |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/exakt-gegen-evolution-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Aufgabe.** Gegeben $n$ Sendungen mit Volumen $w_i$, Erlös $p^1_i$, Pünktlichkeitsgewinn $p^2_i$ (ganze Zahlen) und Kapazität $c = \lfloor \tfrac12 \sum_i w_i \rfloor$:
        """
    )
    st.markdown(r"$$\max_{x \in \{0,1\}^n}\; \big(f_1(x), f_2(x)\big) = \Big(\sum_i p^1_i x_i,\; \sum_i p^2_i x_i\Big) \quad \text{unter} \quad \sum_i w_i x_i \le c.$$")
    st.markdown(
        r"""
**Dominanz und Front.** Ein Vektor $a$ dominiert $b$, wenn $a \ge b$ in beiden Zielen und $a \ne b$. Die Front $Y_N$ ist die Menge der Bildvektoren zulässiger $x$, die von keinem Bildvektor dominiert werden. Gleiche Vektoren dominieren sich nicht, mehrere Ladungen können denselben Frontpunkt erreichen.

**DP (Nemhauser und Ullmann 1969).** Zustände $(w, f_1, f_2)$ nach den ersten $i$ Sendungen; mit der Sendung $i+1$ entsteht die Menge
        """
    )
    st.markdown(r"$$S_{i+1} = \mathrm{ND}\big(S_i \cup \{(w + w_{i+1},\, f_1 + p^1_{i+1},\, f_2 + p^2_{i+1}) : (w, f_1, f_2) \in S_i,\; w + w_{i+1} \le c\}\big),$$")
    st.markdown(
        r"""
wobei $\mathrm{ND}$ alle Zustände entfernt, die ein anderer Zustand mit **nicht größerem Volumen und nicht kleineren Zielwerten** dominiert (bei gleichen Zuständen bleibt einer). Für den Rucksack mit **einem** Gewinn und einem Gewicht gibt Röglin (Satz 4) eine Umsetzung an, deren Aufwand proportional zur Summe der Zustandszahlen ist. Mit zwei Gewinnen wie hier lassen sich die dominierten Zustände nach Röglin nicht mehr in linearer Zeit entfernen; die Demo sortiert die Kandidaten je Sendung und geht sie mit einer Treppenliste der behaltenen Zielpaare durch.

**Unterstützt.** Ein Frontpunkt heißt unterstützt, wenn er auf der oberen konvexen Hülle der Front liegt, also für ein Gewicht $\lambda \in (0,1)$ den Wert $\lambda f_1 + (1-\lambda) f_2$ maximiert. Nur solche Punkte findet eine Gewichtssumme; Punkte im Inneren einer Hüllenkante maximieren den Wert nur bei einem einzigen Gewicht (Gleichstand), eine Gewichtssumme trifft sie also nur zufällig.

**NSGA-II.** Rang durch Schälen der nichtdominierten Fronten; Crowding-Distanz eines Punkts $x$ im Rang: Summe über beide Ziele der Differenz der Nachbarn, geteilt durch die Spannweite,
        """
    )
    st.markdown(r"$$d(x) = \sum_{j=1}^{2} \frac{f_j(x^{+}) - f_j(x^{-})}{f_j^{\max} - f_j^{\min}}, \qquad d = \infty \text{ an den Rändern.}$$")
    st.markdown(
        r"""
**MOEA/D.** Teilaufgabe mit Gewichtung $\lambda = (\lambda_1, \lambda_2)$ und Idealpunkt $z^*$ (beste gesehene Werte) minimiert die Tschebyscheff-Funktion, in der jede Abweichung durch die Spannweite $r_j$ der Archivwerte in Ziel $j$ (mindestens 1) geteilt wird; Gewichte unter $10^{-6}$ werden auf $10^{-6}$ angehoben:
        """
    )
    st.markdown(r"$$g(x \mid \lambda, z^*) = \max_{j} \; \frac{\lambda_j \,\big(z^*_j - f_j(x)\big)}{r_j}.$$")
    st.markdown(
        r"""
**Abweichungen von den Vorlagen** (beide Verfahren sind eigene Fassungen). NSGA-II: Von Lösungen mit gleichem Zielvektor bleibt nur eine, die Population kann deshalb kleiner als $N$ sein. MOEA/D: Alle Kinder einer Generation entstehen aus der Population zu ihrem Beginn (nach K. Li ersetzt das ursprüngliche Verfahren sofort nach jedem Kind); jedes Kind ersetzt höchstens zwei Lösungen (ursprünglich beliebig viele in der Nachbarschaft); die Wahl aus der ganzen Population mit Wahrscheinlichkeit 0,1 stammt nach K. Li aus einer späteren Variante.

**Gefunden und Anteil.** Mit dem Archiv $A$ aller gesehenen nichtdominierten Vektoren ist der Anteil gefundener Punkte
        """
    )
    st.markdown(r"$$\text{Anteil} = \frac{|Y_N \cap A|}{|Y_N|}.$$")
    st.markdown(
        r"""
**Hypervolumen** (beide Ziele maximiert, Referenzpunkt $r$): Fläche der Vereinigung der Rechtecke $[r_1, f_1] \times [r_2, f_2]$ über die Punkte der Menge; als Verhältnis zum Hypervolumen der exakten Front.

**ε-Überdeckung (additiv, normiert).** Eine Auswahl $S \subseteq Y_N$ überdeckt mit $\varepsilon$, wenn für jedes $y \in Y_N$ ein $s \in S$ existiert mit
        """
    )
    st.markdown(r"$$\max_{j} \; \frac{y_j - s_j}{f_j^{\max} - f_j^{\min}} \le \varepsilon.$$")
    st.markdown(
        r"""
Die kleinste Auswahl liefert die gierige Überdeckung der Intervalle (jeder Frontpunkt wird zum Intervall der Punkte, die ihn überdecken). Das ist der **additive, auf die Spannweite normierte** Abstand, nicht die multiplikative ε-Approximation von Papadimitriou und Yannakakis (2000).

**Literatur.** Gelesen: H. Röglin, *Smoothed Analysis of Pareto Curves in Multiobjective Optimization* (arXiv 2010.11064), Algorithmus 1 und Satz 4; W. Zheng, B. Doerr, *Mathematical Runtime Analysis for the NSGA-II* (arXiv 2112.08581), Beschreibung des Verfahrens; K. Li, *Decomposition Multi-Objective Evolutionary Optimization* (arXiv 2108.09588), Beschreibung von MOEA/D; Zitzler, Thiele, Laumanns, Fonseca, Grunert da Fonseca (2003, IEEE TEC 7(2):117–132); Auger, Bader, Brockhoff, Zitzler (FOGA 2009), Einleitung und Abschnitt 4.
Nur zitiert nach diesen Arbeiten: Nemhauser, Ullmann (1969) und Papadimitriou, Yannakakis (2000) nach Röglin; Deb, Pratap, Agarwal, Meyarivan (2002) nach Zheng und Doerr; Zhang, Li (2007) nach K. Li; Zitzler, Thiele (1998) nach Zitzler u. a.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
