"""Verdikte der Experimente als reine Funktionen: jede liefert (Art, Text), die App ruft `getattr(st, Art)(Text)`.

Regeln (DEMO-PLAYBOOK §11a): Zählungen statt Urteilswörter, jede Aussage mit ihren Voraussetzungen im selben Satz, ein Fall ohne Effekt hat einen eigenen Zweig.
Zähleinheiten bleiben getrennt: Auswertungen (Evolution), Sekunden (Wanduhr), Punkte der Front."""

import math

from egv_stats import de

ALGO_NAMES = {"nsga2": "NSGA-II", "moead": "MOEA/D"}


def pct(x: float, digits: int = 1) -> str:
    """Anteil 0 bis 1 als Prozentangabe mit Komma."""
    return f"{de(100 * x, digits)} %"


def thousands(n: int) -> str:
    """Ganzzahl mit geschütztem Leerzeichen als Tausendertrenner (zwanzigtausend wird „20 000“, ohne Zeilenumbruch in der Zahl)."""
    return f"{int(n):,}".replace(",", " ")


def secs(t: float) -> str:
    return f"{de(t, 2)} s"


def _pm(m: float, se: float, digits: int = 3) -> str:
    return f"{de(m, digits)}" if math.isnan(se) else f"{de(m, digits)} ± {de(se, digits)}"


def verdict_found(algo: str, budget: int, share: float, se: float, front_size: int, n_whole: int, n_runs: int, t_dp: float, t_evo: float) -> tuple[str, str]:
    """Kernfrage von E1: Anteil der Frontpunkte, den die Evolution bei diesem Budget im Mittel findet, ganze Front in wie vielen Läufen, DP-Zeit daneben."""
    name = ALGO_NAMES[algo]
    pts = "des einzigen Frontpunkts" if front_size == 1 else f"der {front_size} Frontpunkte"
    base = (f"Bei {thousands(budget)} Auswertungen findet {name} im Mittel {pct(share)}{'' if math.isnan(se) else ' (± ' + pct(se) + ' Standardfehler)'} {pts}; "
            f"die ganze Front liegt in {n_whole} von {n_runs} Läufen im Archiv. Ein Lauf braucht {secs(t_evo)}, die DP liefert die ganze Front in {secs(t_dp)}.")
    if share >= 0.99:
        return "success", "Hier fehlen im Mittel weniger als 1 % der Frontpunkte. " + base
    if share >= 0.8:
        return "info", base
    return "warning", base


def verdict_where(groups: dict[str, tuple[float | None, int]], n_runs: int) -> tuple[str, str]:
    """E2: Anteil fehlender Frontpunkte je Gruppe (Wert, Zahl der Punkte der Gruppe; Wert None bei leerer Gruppe), gemittelt über n_runs Läufe einer Instanz.
    Schlüssel: randpunkte, mitte (mittleres Drittel), unterstuetzt, nicht_unterstuetzt."""
    def part(key, label):
        v, k = groups.get(key, (None, 0))
        return None if v is None or k == 0 else f"{label} {pct(v)} (von {k})"
    parts = [p for p in (part("randpunkte", "beide Randpunkte"), part("mitte", "mittleres Drittel"), part("unterstuetzt", "unterstützte Punkte"),
                         part("nicht_unterstuetzt", "nicht unterstützte Punkte")) if p]
    vals = [v for v, k in groups.values() if v is not None and k > 0]
    if not vals or max(vals) == 0:
        return "success", f"In diesen {n_runs} Läufen fehlt kein Frontpunkt."
    text = "Fehlende Frontpunkte: " + "; ".join(parts) + f". Gezählt über {n_runs} Läufe auf dieser einen Instanz; eine allgemeine Aussage über die Lage fehlender Punkte folgt daraus nicht."
    r, m = groups.get("randpunkte", (None, 0)), groups.get("mitte", (None, 0))
    if r[0] is not None and m[0] is not None and r[1] and m[1]:
        rel = "häufiger" if r[0] > m[0] else ("seltener" if r[0] < m[0] else "gleich oft")
        text += f" Hier fehlen die Randpunkte {rel} als die Mitte."
    return "info", text


def verdict_support(diff: float, se: float, algo: str, cell: str) -> tuple[str, str]:
    """E2, eingefroren: Anteil fehlender nicht unterstützter minus unterstützter Punkte (Instanzmittel ± Standardfehler, 20 Instanzen)."""
    name = ALGO_NAMES[algo]
    z = diff / se if se and not math.isnan(se) else 0.0
    if abs(z) <= 2:
        return "info", f"{name}, Zelle {cell}: nicht unterstützte minus unterstützte Punkte {de(diff, 3)} ± {de(se, 3)} (unter 2 Standardfehlern): kein Unterschied nachweisbar."
    return "info", f"{name}, Zelle {cell}: nicht unterstützte Punkte fehlen {'häufiger' if diff > 0 else 'seltener'} als unterstützte ({de(diff, 3)} ± {de(se, 3)}, {de(abs(z), 1)} Standardfehler)."


def verdict_hv(d_hv: float, se_hv: float, d_an: float, se_an: float, n_discordant: int, n_inst: int, a: str = "NSGA-II", b: str = "MOEA/D") -> tuple[str, str]:
    """E3: gepaarter Vergleich zweier Verfahren, Differenz a minus b je Instanz: Hypervolumen-Verhältnis gegen Anteil gefundener Punkte."""
    z_hv = d_hv / se_hv if se_hv and not math.isnan(se_hv) else 0.0
    z_an = d_an / se_an if se_an and not math.isnan(se_an) else 0.0
    head = (f"{a} minus {b}, gepaart über {n_inst} Instanzen: Anteil gefundener Punkte {de(d_an, 3)} ± {de(se_an, 3)} (z = {de(z_an, 1)}), "
            f"Hypervolumen-Verhältnis {de(d_hv, 4)} ± {de(se_hv, 4)} (z = {de(z_hv, 1)}). In {n_discordant} von {n_inst} Instanzen ordnen die beiden Maße die Verfahren verschieden.")
    if d_hv * d_an < 0 and abs(z_hv) > 2 and abs(z_an) > 2:
        return "warning", head + " Die Mittel haben verschiedene Vorzeichen: das Hypervolumen kehrt die Rangfolge gegenüber dem Anteil um."
    if abs(z_hv) < abs(z_an):
        return "info", head + " Das Hypervolumen trennt die Verfahren hier schwächer als der Anteil gefundener Punkte."
    return "info", head + " Das Hypervolumen trennt die Verfahren hier nicht schwächer als der Anteil gefundener Punkte."


def verdict_budget(rows: list[tuple[int, float]], whole: float | None = None) -> tuple[str, str]:
    """Budgetverlauf: rows = [(Auswertungen, Anteil)] aufsteigend; whole = Anteil der Läufe mit ganzer Front bei der letzten Stufe."""
    (b0, s0), (b1, s1) = rows[0], rows[-1]
    text = f"Von {thousands(b0)} auf {thousands(b1)} Auswertungen steigt der Anteil gefundener Punkte von {pct(s0)} auf {pct(s1)}"
    if whole is not None:
        text += f"; bei {thousands(b1)} liegt die ganze Front in {pct(whole, 0)} der Läufe im Archiv"
    if s1 - s0 < 0.005:
        return "info", text + ": mehr Budget ändert hier fast nichts (Unterschied unter 0,5 Prozentpunkten)."
    return "info", text + "."


def verdict_population(best_factor: float | None, diff: float, se: float, algo: str) -> tuple[str, str]:
    """E4: beste Population im Raster als Vielfaches der Frontgröße (Raster, keine Messung) und Unterschied abgestimmt minus Standard."""
    name = ALGO_NAMES[algo]
    bf = "" if best_factor is None else f"Die beste Population im Raster lag bei {name} beim {de(best_factor, 2)}-Fachen der mittleren Frontgröße (Raster auf wenigen Instanzen, keine Messung). "
    z = diff / se if se and not math.isnan(se) else 0.0
    if abs(z) <= 2:
        return "info", bf + f"Abgestimmte und Standard-Einstellung unterscheiden sich um {de(diff, 3)} ± {de(se, 3)} (unter 2 Standardfehlern): kein Unterschied nachweisbar."
    return "info", bf + f"Abgestimmt minus Standard: {de(diff, 3)} ± {de(se, 3)} ({de(abs(z), 1)} Standardfehler)."


def first_level(share_by_budget: dict[int, float], level: float) -> int | None:
    """Kleinste Budgetstufe, deren Anteil mindestens `level` erreicht (None, wenn keine)."""
    for b in sorted(share_by_budget):
        if share_by_budget[b] >= level:
            return b
    return None


def verdict_cost(t_dp: float, t_evo_by_budget: dict[int, float], share_by_budget: dict[int, float], level: float = 0.9, n_runs: int = 1, n: int | None = None) -> tuple[str, str]:
    """E5: wann ist die exakte Rechnung billiger? Nennt den Maßstab: (a) festes Budget: Zeit der Evolution gegen DP-Zeit; (b) Zeit bis zur ganzen Front (DP)
    gegen die Zeit der Evolution bis zum ersten Budget mit Anteil >= level. Zwei Zähleinheiten, getrennt: Sekunden und Auswertungen."""
    budgets = sorted(t_evo_by_budget)
    b_min = budgets[0]
    unit = "im Mittel über die Läufe" if n_runs > 1 else "in einem Lauf"
    a = (f"Maßstab (a), festes Budget: {thousands(b_min)} Auswertungen brauchen {secs(t_evo_by_budget[b_min])} gegen {secs(t_dp)} für die DP; "
         f"die Evolution ist damit {'schneller' if t_evo_by_budget[b_min] < t_dp else 'nicht schneller'}, findet aber {pct(share_by_budget[b_min])} der Front ({unit}), die DP alle Punkte. ")
    lv = first_level(share_by_budget, level)
    if lv is None:
        bmax = budgets[-1]
        b = (f"Maßstab (b), Zeit bis zur ganzen Front gegen Zeit bis zum Anteil {de(level, 1)}: Der Anteil {de(level, 1)} wird bis {thousands(bmax)} Auswertungen ({secs(t_evo_by_budget[bmax])}) "
             f"nicht erreicht (höchster Anteil {pct(share_by_budget[bmax])}); die DP ist nach {secs(t_dp)} fertig.")
        kind = "success"
    else:
        t_e = t_evo_by_budget[lv]
        s_lv = share_by_budget[lv]
        b = (f"Maßstab (b), Zeit bis zur ganzen Front gegen Zeit bis zum Anteil {de(level, 1)}: Die DP liefert die ganze Front nach {secs(t_dp)}; die Evolution erreicht den Anteil "
             f"{de(level, 1)} erstmals bei {thousands(lv)} Auswertungen nach {secs(t_e)} (Anteil dann {pct(s_lv)}). ")
        b += "Die DP ist dann schneller." if t_dp < t_e else "Die Evolution erreicht den Anteil früher, hat aber nicht notwendig die ganze Front."
        kind = "info"
    tail = "" if n is None else f" Gilt für n = {n}; für n ≥ 300 ist die Evolution nur an einzelnen Instanzen gemessen (Tabelle unten)."
    return kind, a + b + tail


def verdict_select(rule_label: str, k_rule: int | None, k_best: int, pct_eps: float, front_size: int) -> tuple[str, str]:
    """E6: wie viele Punkte braucht die Regel für ε gegen das Optimum?"""
    if k_rule is None:
        return "warning", (f"{rule_label} erreicht ε = {de(pct_eps, 0)} % für kein k bis {front_size} Punkte; optimal genügen {k_best} von {front_size} Punkten.")
    f = k_rule / k_best
    if k_rule == k_best:
        return "success", f"{rule_label} braucht {k_rule} Punkte, optimal sind {k_best} (Faktor 1,00): hier kein Mehrbedarf (ε = {de(pct_eps, 0)} %, Front mit {front_size} Punkten)."
    return "info", f"{rule_label} braucht {k_rule} Punkte gegen {k_best} optimal (Faktor {de(f, 2)}) für ε = {de(pct_eps, 0)} % bei einer Front mit {front_size} Punkten."


# ------------------------------------------------------------------------------------------------------------------- eingefrorene Tabellen
def verdict_algos(cell: str, m: float, se: float, z: float, n_pos: int, n: int, variant: str) -> tuple[str, str]:
    """Tabelle A, gepaart: NSGA-II minus MOEA/D im Anteil gefundener Punkte (Instanz-Mittel über die Zufalls-Seeds), eine Zelle, eine Einstellung."""
    head = (f"Zelle {cell}, {variant}: NSGA-II minus MOEA/D im Anteil gefundener Punkte {de(m, 3)} ± {de(se, 3)} (z = {de(z, 1)}); "
            f"NSGA-II liegt in {n_pos} von {n} Instanzen vorn.")
    if abs(z) <= 2:
        return "info", head + " Unter 2 Standardfehlern: kein Unterschied nachweisbar."
    return "info", head + (" NSGA-II findet in dieser Zelle im Mittel mehr." if m > 0 else " MOEA/D findet in dieser Zelle im Mittel mehr.")


def verdict_cells(rows: list[tuple[str, float, float]], algo: str, variant: str, budget: int = 20000) -> tuple[str, str]:
    """Tabelle A: rows = [(Zelle, Anteil, Frontgröße im Mittel)] für ein Verfahren und eine Einstellung; nennt kleinsten und größten Anteil mit der Zelle."""
    lo, hi = min(rows, key=lambda r: r[1]), max(rows, key=lambda r: r[1])
    return "info", (f"{ALGO_NAMES[algo]} ({variant}, {thousands(budget)} Auswertungen, 20 Instanzen je Zelle): der mittlere Anteil gefundener Punkte reicht von {pct(lo[1])} ({lo[0]}, "
                    f"im Mittel {de(lo[2], 1)} Frontpunkte) bis {pct(hi[1])} ({hi[0]}, im Mittel {de(hi[2], 1)} Frontpunkte). Nur diese vier Zellen sind gemessen.")


def verdict_ref(lo: float, hi: float, ref_label: str) -> tuple[str, str]:
    """E3: Änderung des Hypervolumen-Verhältnisses beim Wechsel des Referenzpunkts (über alle Instanz-Mittel der Tabelle)."""
    return "info", (f"Referenzpunkt „{ref_label}“ statt Nadir − 1: das Hypervolumen-Verhältnis ändert sich um {de(lo, 4)} bis {de(hi, 4)} (Spanne über alle Instanz-Mittel der vier Zellen, beider Verfahren "
                    f"und der abgestimmten Einstellung); der Anteil gefundener Punkte hängt vom Referenzpunkt nicht ab.")


def verdict_big(n: int, fam: str, ck: int, lo: float, hi: float, mean: float, n_runs: int, t_dp_lo: float, t_dp_hi: float, secs_evo: tuple[float, float]) -> tuple[str, str]:
    """Tabelle S3/S4: NSGA-II bei größerem n (nicht für n und Budget abgestimmt)."""
    return "info", (f"n = {n}, {fam}, NSGA-II (Standard- und große Einstellung, nicht für dieses n abgestimmt), {thousands(ck)} Auswertungen: Anteil gefundener Punkte {pct(lo)} bis {pct(hi)} über {n_runs} Läufe "
                    f"(Mittel der Instanz-Mittel {pct(mean)}); ein Lauf {de(secs_evo[0], 1)} bis {de(secs_evo[1], 1)} s, die DP je Instanz {de(t_dp_lo, 1)} bis {de(t_dp_hi, 1)} s.")


def verdict_dp_times(rows: list[tuple[str, int, float, float, float, float]]) -> tuple[str, str]:
    """S5: rows = [(Familie, n, DP-Zeit min, DP-Zeit max, Evolution min, Evolution max)] in Sekunden (Wanduhr, belasteter Rechner, je Instanz ein Wert)."""
    parts = [f"{fam}, n = {n}: DP {de(a, 2)} bis {de(b, 2)} s" + (f", NSGA-II (20 000 Auswertungen) {de(c, 2)} bis {de(d, 2)} s" if not math.isnan(c) else "") for fam, n, a, b, c, d in rows]
    return "info", "Zeiten je Instanz, Wanduhr auf einem belasteten Rechner (Verteilung, keine Konstante): " + "; ".join(parts) + "."


def verdict_spearman(rho_neg: float, rho_unc: float, pct_eps: int, q_neg: float, q_unc: float) -> tuple[str, str]:
    """E6, eingefroren: Zusammenhang zwischen Lückenungleichmäßigkeit (Variationskoeffizient der Abstände benachbarter Punkte) und Mehrbedarf der gleichmäßigen Auswahl nach Rang."""
    return "info", (f"ε = {pct_eps} %, 20 Fronten je Familie: Mehrbedarf der Auswahl nach Rang gegen das Optimum im Mittel Faktor {de(q_neg, 2)} (gegenläufig) und {de(q_unc, 2)} (unkorreliert); "
                    f"Rangkorrelation (Spearman) zwischen Ungleichmäßigkeit der Lücken und Mehrbedarf {de(rho_neg, 2)} (gegenläufig) und {de(rho_unc, 2)} (unkorreliert).")
