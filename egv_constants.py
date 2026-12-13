"""Konstanten: Regler-Grenzen, feste Annahmen, Farben, Presets, Zeitgrenzen der Live-Rechnung."""

N_MIN, N_MAX, DEFAULT_N = 20, 50, 50          # Instanzgröße live (DP bis n = 50 in höchstens ~0,3 s; Aufzählung nur im Test bis n = 20)
E5_N_MIN, E5_N_MAX, E5_DEFAULT_N = 20, 70, 50  # Experiment E5: DP bis n = 70 (0,8 bis 0,9 s je Instanz, gemessen), größere n nur eingefroren
RUNS_MIN, RUNS_MAX, DEFAULT_RUNS = 1, 10, 5
SEED_MAX = 999999
DEFAULT_SEED, DEFAULT_RUNSEED = 40003, 1
BUDGETS = (2000, 5000, 10000, 20000, 50000, 100000, 200000)  # Auswertungen: alle Vielfache von 20, 50, 100 und 200 (so enden alle Läufe genau bei B)
DEFAULT_BUDGET = 20000
LIVE_LIMIT_SEC = 8.0   # lokal: Läufe x Sekunden je Lauf höchstens so viel (Faktor 2,5 Reserve zur Grenze von 20 s je Klick in der Cloud; Cloud nicht gemessen)
COMPLEXITY = "Rechenaufwand am Regler-Maximum: Evolution O(Budget * n) je Lauf (Auswertungen mal Gegenstände), DP O(Summe der Zustände) mit über 10^4 Zuständen bei n = 50 (Werte bis 100); Live-Rechnung höchstens 8 s lokal."

FAMILY_KEYS = ("unc_100", "neg_10", "neg_100")
FAMILY_LABELS = {"unc_100": "unkorreliert, Werte bis 100", "neg_10": "gegenläufig, Werte bis 10", "neg_100": "gegenläufig, Werte bis 100"}
FAMILY_PARAMS = {"unc_100": ("unc", 100), "neg_10": ("neg", 10), "neg_100": ("neg", 100)}
FAMILY_CELL = {"unc_100": "unc_100_50", "neg_10": "neg_10_50", "neg_100": "neg_100_50"}  # Zelle der Messung, deren abgestimmte Einstellung live gilt (n = 50)
CELLS = ("unc_100_50", "neg_10_50", "neg_100_30", "neg_100_50")
CELL_LABELS = {"unc_100_50": "unkorreliert, Werte bis 100, n = 50", "neg_10_50": "gegenläufig, Werte bis 10, n = 50",
               "neg_100_30": "gegenläufig, Werte bis 100, n = 30", "neg_100_50": "gegenläufig, Werte bis 100, n = 50"}
ALGO_LABELS = {"nsga2": "NSGA-II", "moead": "MOEA/D"}
VARIANT_LABELS = {"abgestimmt": "abgestimmt (auf getrennten Instanzen)", "standard": "Standard (N = 100, Mutationsrate 1,0/n)"}
REF_LABELS = {"nadir": "Nadir − 1 (Standard)", "fern01": "Nadir − 1 − 0,1 · Spannweite", "fern10": "Nadir − 1 − 1,0 · Spannweite"}

COLOR_ALL = "#2F6B65"       # Frontpunkt in allen Läufen gefunden
COLOR_SOME = "#E6A23C"      # in einem Teil der Läufe
COLOR_NONE = "#C0392B"      # in keinem Lauf
COLOR_LINE = "#4c78a8"
COLOR_B = "#9467bd"
COLOR_GREY = "rgba(150,150,150,0.55)"

# Voreinstellungen (Schnellstart). Jedes Preset setzt jeden Regler (ein fehlender Schlüssel meint den Standardwert).
PRESETS = {
    "Standardfall: unkorreliert, 20 000 Auswertungen": {"family_select": "unc_100", "n_slider": 50, "algo_select": "nsga2", "variant_select": "abgestimmt",
                                                       "budget_select": 20000, "runs_slider": 5, "seed_input": DEFAULT_SEED, "runseed_input": DEFAULT_RUNSEED},
    "Lange Front: gegenläufig, Werte bis 100": {"family_select": "neg_100", "n_slider": 50, "algo_select": "nsga2", "variant_select": "abgestimmt",
                                                "budget_select": 20000, "runs_slider": 5, "seed_input": DEFAULT_SEED, "runseed_input": DEFAULT_RUNSEED},
    "Mehr Budget: 200 000 Auswertungen": {"family_select": "neg_100", "n_slider": 50, "algo_select": "nsga2", "variant_select": "abgestimmt",
                                         "budget_select": 200000, "runs_slider": 5, "seed_input": DEFAULT_SEED, "runseed_input": DEFAULT_RUNSEED},
    "MOEA/D statt NSGA-II": {"family_select": "neg_100", "n_slider": 50, "algo_select": "moead", "variant_select": "abgestimmt",
                             "budget_select": 20000, "runs_slider": 5, "seed_input": DEFAULT_SEED, "runseed_input": DEFAULT_RUNSEED},
    "Kleine Instanz: n = 20": {"family_select": "unc_100", "n_slider": 20, "algo_select": "nsga2", "variant_select": "standard",
                               "budget_select": 20000, "runs_slider": 5, "seed_input": DEFAULT_SEED, "runseed_input": DEFAULT_RUNSEED},
}
PRESET_HELP = {
    "Standardfall: unkorreliert, 20 000 Auswertungen": "50 erfundene Sendungen, Erlös und Pünktlichkeit unabhängig; NSGA-II in der auf anderen Instanzen abgestimmten Einstellung, 5 Läufe mit je 20 000 Auswertungen.",
    "Lange Front: gegenläufig, Werte bis 100": "Erlös und Pünktlichkeit gegenläufig: die Front hat deutlich mehr Punkte, und es fehlt mehr (gleiche Einstellung, gleiches Budget).",
    "Mehr Budget: 200 000 Auswertungen": "Dieselbe lange Front mit zehnmal so vielen Auswertungen: der Anteil gefundener Punkte steigt, die ganze Front liegt trotzdem selten im Archiv.",
    "MOEA/D statt NSGA-II": "Dieselbe Instanz mit MOEA/D (abgestimmt, 20 000 Auswertungen): auf dieser einen Instanz liegt es im Mittel nur wenig unter NSGA-II (weniger als die Streuung der Läufe; der Unterschied über 20 Instanzen steht in Experiment 1), und es braucht je Lauf deutlich länger (eigene Fassungen).",
    "Kleine Instanz: n = 20": "Nur 20 Sendungen, Standard-Einstellung: ein Fall ohne Lücke, das Archiv enthält in diesem Beispiel die ganze Front.",
}
