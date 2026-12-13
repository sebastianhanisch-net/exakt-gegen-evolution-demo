"""Live-Rechnungen der App (ohne Streamlit): Instanz und Wahrheit, Läufe der Evolution mit Zeitgrenze, Hilfsfunktionen der Experimente.

Zeitgrenze: Läufe x Sekunden je Lauf höchstens `LIVE_LIMIT_SEC` (lokal gemessen, Cloud nicht gemessen); die erwartete Zeit steht vor dem Klick."""

import time
from dataclasses import dataclass

import numpy as np

import egv_constants as C
import egv_select as S
import egv_tables as T
from egv_data import Instance, make_instance
from egv_evo import STANDARD, Problem, run
from egv_truth import dp_front, found_mask, group_masks, hypervolume, reference_points, supported_mask


@dataclass(frozen=True)
class Settings:
    family_key: str = "unc_100"
    n: int = C.DEFAULT_N
    algo: str = "nsga2"
    variant: str = "abgestimmt"
    budget: int = C.DEFAULT_BUDGET
    runs: int = C.DEFAULT_RUNS
    seed: int = C.DEFAULT_SEED
    runseed: int = C.DEFAULT_RUNSEED


def instance_of(s: Settings, seed_offset: int = 0) -> Instance:
    fam, R = C.FAMILY_PARAMS[s.family_key]
    return make_instance(s.n, fam, R, s.seed + seed_offset)


def config_for(family_key: str, algo: str, variant: str) -> dict:
    """Einstellung des Verfahrens: Standard oder die auf getrennten Instanzen abgestimmte der Zelle (n = 50) dieser Familie."""
    if variant == "standard":
        return dict(STANDARD[algo])
    return dict(T.tables()["tune"]["cells"][C.FAMILY_CELL[family_key]]["algos"][algo]["best"])


def seconds_per_run(family_key: str, algo: str, variant: str, budget: int) -> float:
    """Erwartete Sekunden je Lauf bei n = 50 (gemessen, belasteter Rechner): linear im Budget, nie kleiner als der gemessene Wert der nächsten Stufe."""
    d = T.tables()["live"]["sec"][C.FAMILY_CELL[family_key]][algo][variant]
    base = d["20000"] * budget / 20000
    return max(base, d.get(str(budget), 0.0))


def allowed_runs(requested: int, sec_each: float, limit: float = C.LIVE_LIMIT_SEC) -> int:
    """Wie viele der gewünschten Läufe passen in die Zeitgrenze (mindestens ein Lauf)?"""
    return max(1, min(int(requested), int(limit // max(sec_each, 1e-9))))


@dataclass
class Truth:
    F: np.ndarray
    counts: list
    dp_sec: float
    supported: np.ndarray
    groups: dict
    refs: dict
    hv_front: dict


def compute_truth(inst: Instance) -> Truth:
    t = time.perf_counter()
    F, counts = dp_front(inst)
    dp_sec = time.perf_counter() - t
    refs = reference_points(F)
    return Truth(F, counts, dp_sec, supported_mask(F), group_masks(F), refs, {k: hypervolume(F, refs[k]) for k in refs})


@dataclass
class LiveRuns:
    masks: np.ndarray       # (Läufe, Frontpunkte) bool: im Archiv gefunden
    shares: np.ndarray      # Anteil gefundener Punkte je Lauf
    seconds: np.ndarray     # Sekunden je Lauf (Wanduhr)
    hv: dict                # Referenzname -> Hypervolumen-Verhältnisse je Lauf
    cfg: dict
    evals: int


def run_live(inst: Instance, truth: Truth, algo: str, cfg: dict, budget: int, runs: int, runseed: int, runseed_offset: int = 0) -> LiveRuns:
    """`runs` Läufe mit den Zufalls-Seeds runseed + 1000 * runseed_offset + 0..runs-1 auf derselben Instanz."""
    prob = Problem(inst)
    masks, secs = [], []
    hv = {k: [] for k in truth.refs}
    evals = 0
    for r in range(runs):
        res = run(algo, prob, cfg, budget, runseed + 1000 * runseed_offset + r)
        masks.append(found_mask(truth.F, res.archive))
        secs.append(res.seconds)
        evals = res.evals
        for k in truth.refs:
            hv[k].append(hypervolume(res.archive, truth.refs[k]) / truth.hv_front[k])
    M = np.array(masks)
    return LiveRuns(M, M.mean(axis=1), np.array(secs), {k: np.array(v) for k, v in hv.items()}, cfg, evals)


def where_missing(truth: Truth, runs: LiveRuns) -> dict[str, tuple[float | None, int]]:
    """Anteil fehlender Frontpunkte je Gruppe (gemittelt über die Läufe) mit der Zahl der Punkte der Gruppe, für `verdict_where`."""
    g = truth.groups
    out = {}
    for key, mask in (("randpunkte", g["randpunkte"]), ("mitte", g["drittel2"]), ("unterstuetzt", g["unterstuetzt"]), ("nicht_unterstuetzt", g["nicht_unterstuetzt"])):
        k = int(mask.sum())
        out[key] = (None, 0) if k == 0 else (float(1 - runs.masks[:, mask].mean()), k)
    return out


def front_found_fraction(runs: LiveRuns) -> np.ndarray:
    """Je Frontpunkt: in welchem Anteil der Läufe gefunden."""
    return runs.masks.mean(axis=0)


# ------------------------------------------------------------------------------------------------------------ E4: Populationsraster live
POP_FACTORS = (0.5, 1.0, 2.0, 4.0)
POP_MUTS = (0.25, 0.5, 1.0, 2.0)
POP_BUDGET = 20000
POP_SEEDS = 3


def pop_population(factor: float, P: float) -> int:
    """Populationsgröße als Vielfaches der Frontgröße, auf 4 bis 400 begrenzt."""
    return int(min(400, max(4, round(factor * P))))


def run_population_grid(s: Settings, mut: float) -> dict:
    """NSGA-II, Budget 20 000, 2 Instanzen (Zufalls-Seed der Instanz und +1) x 3 Zufalls-Seeds, Population = Faktor x mittlere Frontgröße der beiden Instanzen.
    Rückgabe: {"P": mittlere Frontgröße, "rows": [(Faktor, N, Mittel, SE)], "standard": (Mittel, SE)} (Instanz-Mittel über die Zufalls-Seeds, SE über die Instanzen)."""
    insts = [instance_of(s, k) for k in range(2)]
    truths = [compute_truth(i) for i in insts]
    P = float(np.mean([len(t.F) for t in truths]))
    probs = [Problem(i) for i in insts]

    def score(cfg):
        per = []
        for prob, t in zip(probs, truths):
            per.append(np.mean([found_mask(t.F, run("nsga2", prob, cfg, POP_BUDGET, s.runseed + 17 * q).archive).mean() for q in range(POP_SEEDS)]))
        return per

    rows = []
    for f in POP_FACTORS:
        N = pop_population(f, P)
        per = score({"N": N, "mut": mut})
        rows.append((f, N, float(np.mean(per)), per))
    return {"P": P, "rows": rows, "standard": score(STANDARD["nsga2"])}


# ------------------------------------------------------------------------------------------------------------ E5: Kosten
COST_CKS = (20000, 100000, 500000)


def run_cost(s: Settings, n: int) -> dict:
    """E5: DP einer Instanz (n bis 70) und ein NSGA-II-Lauf (abgestimmt) mit Zwischenständen bei 20 000, 100 000, 500 000 Auswertungen."""
    inst = make_instance(n, *C.FAMILY_PARAMS[s.family_key], s.seed)
    truth = compute_truth(inst)
    cfg = config_for(s.family_key, "nsga2", "abgestimmt")
    res = run("nsga2", Problem(inst), cfg, COST_CKS[-1], s.runseed, ckpts=COST_CKS)
    return {"n": n, "P": len(truth.F), "dp_sec": truth.dp_sec, "dp_peak": max(truth.counts), "dp_total": int(sum(truth.counts)), "cfg": cfg,
            "sec": {c: res.times[c] for c in COST_CKS}, "share": {c: float(found_mask(truth.F, res.snaps[c]).mean()) for c in COST_CKS}}


def cost_seconds_estimate(family_key: str, n: int) -> float:
    """Erwartete Sekunden für E5: DP (n = 50 etwa 0,1 bis 0,25 s, n = 70 etwa 0,8 bis 0,9 s: grob quadratisch gestützt) plus 500 000 Auswertungen NSGA-II."""
    ev = seconds_per_run(family_key, "nsga2", "abgestimmt", 500000) * n / 50
    dp = 0.3 if n <= 50 else 1.0
    return dp + ev


# ------------------------------------------------------------------------------------------------------------ E6: Auswahl
def selection_view(F: np.ndarray, pct: float, rule: str) -> dict:
    """E6: Zahl der Punkte, die die Regel für ε = pct Prozent braucht, gegen das Optimum. rule: "rang", "bogen" oder "optimal"."""
    k_best = S.k_opt(F, pct)
    if rule == "optimal":
        idx = S.optimal_selection(F, pct)
        return {"k": k_best, "k_opt": k_best, "idx": idx}
    k = S.first_k(F, pct, rule)
    idx = [] if k is None else (S.rank_selection(len(F), k) if rule == "rang" else S.arc_selection(F, k))
    return {"k": k, "k_opt": k_best, "idx": idx, "opt_idx": S.optimal_selection(F, pct)}


# ------------------------------------------------------------------------------------------------------------ Handbeispiel (acht erfundene Sendungen)
HAND_W = (3, 5, 4, 2, 6, 4, 3, 5)
HAND_P1 = (8, 3, 6, 2, 9, 4, 7, 1)
HAND_P2 = (2, 8, 3, 7, 1, 6, 4, 9)


def hand_instance() -> Instance:
    return Instance(np.array(HAND_W, dtype=np.int64), np.array(HAND_P1, dtype=np.int64), np.array(HAND_P2, dtype=np.int64), 16, "unc", 10, 0)


def hand_hv_example() -> dict:
    """Zwei Teilmengen der Handbeispiel-Front (fünf bzw. sechs von acht Punkten): Hypervolumen-Verhältnis bei Nadir − 1 und bei einem fernen Referenzpunkt (Nadir − 1 − 1,0 Spannweite)."""
    F, _ = dp_front(hand_instance())
    refs = reference_points(F)
    sets = {"drei innere Punkte fehlen": [i for i in range(len(F)) if i not in (2, 3, 6)], "beide Randpunkte fehlen": [i for i in range(len(F)) if i not in (0, len(F) - 1)]}
    out = {"P": len(F), "sets": {}}
    for name, idx in sets.items():
        out["sets"][name] = {"gefunden": len(idx), "hv": {k: (hypervolume(F[idx], refs[k]), hypervolume(F, refs[k])) for k in ("nadir", "fern10")}}
    return out
