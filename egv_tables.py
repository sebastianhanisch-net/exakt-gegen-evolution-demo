"""Eingefrorene Messtabellen (`egv_tables.json`, erzeugt von `tools/egv_make_tables.py`) und ihre Auswertung.

Die Datei enthält Rohwerte je Instanz (Instanz-Mittel über die Zufalls-Seeds); alle Kennzahlen der App und der README (Mittel, Standardfehler, gepaarte Differenzen, z, Spannen)
werden hier daraus gerechnet, nie als fertige Zahlen gespeichert. Zeiten sind Wanduhr auf einem belasteten Rechner: Verteilungen, keine Konstanten."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from egv_stats import mean_se, n_discordant, n_positive, paired

TABLES_PATH = Path(__file__).resolve().parent / "egv_tables.json"


@lru_cache(maxsize=1)
def tables() -> dict:
    return json.loads(TABLES_PATH.read_text(encoding="utf-8"))


def _arr(x) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in x], dtype=float)


# ------------------------------------------------------------------------------------------------------------ S1: Messung (20 Instanzen x 10 Zufalls-Seeds, 20 000)
def s1_cell(cell: str) -> dict:
    return tables()["s1"]["cells"][cell]


def s1_front_mean(cell: str) -> float:
    return float(np.mean(s1_cell(cell)["P"]))


def s1_values(cell: str, algo: str, variant: str, key: str = "share") -> np.ndarray:
    """Instanz-Mittel (20 Werte) von share, whole, sec oder hv:<ref>."""
    d = s1_cell(cell)["algos"][algo][variant]
    if key.startswith("hv:"):
        return _arr(d["hv"][key[3:]])
    return _arr(d[key])


def s1_stat(cell: str, algo: str, variant: str, key: str = "share") -> tuple[float, float]:
    """(Mittel über die Instanz-Mittel, Standardfehler über die Instanzen)."""
    return mean_se(s1_values(cell, algo, variant, key))


def s1_paired_algos(cell: str, variant: str = "abgestimmt", key: str = "share") -> tuple[float, float, float, int, int]:
    """NSGA-II minus MOEA/D je Instanz: (Mittel, SE, z, Instanzen mit NSGA-II vorn, Instanzen)."""
    d = s1_values(cell, "nsga2", variant, key) - s1_values(cell, "moead", variant, key)
    m, se, z = paired(d)
    return m, se, z, n_positive(d), len(d)


def s1_discordant(cell: str, variant: str = "abgestimmt") -> int:
    """In wie vielen Instanzen ordnen Anteil und Hypervolumen-Verhältnis (Referenz Nadir − 1) die beiden Verfahren verschieden?"""
    return n_discordant(s1_values(cell, "nsga2", variant) - s1_values(cell, "moead", variant),
                        s1_values(cell, "nsga2", variant, "hv:nadir") - s1_values(cell, "moead", variant, "hv:nadir"))


def s1_variant_diff(cell: str, algo: str, key: str = "share") -> tuple[float, float, float]:
    """Abgestimmt minus Standard (Instanz für Instanz): (Mittel, SE, z)."""
    return paired(s1_values(cell, algo, "abgestimmt", key) - s1_values(cell, algo, "standard", key))


def s1_miss(cell: str, algo: str, group: str, variant: str = "abgestimmt") -> tuple[float, float, int]:
    """Mittlerer Anteil fehlender Punkte der Gruppe (Instanz-Mittel), SE, Zahl der Instanzen mit nichtleerer Gruppe."""
    v = _arr(s1_cell(cell)["algos"][algo][variant]["miss"][group])
    m, se = mean_se(v)
    return m, se, int((~np.isnan(v)).sum())


def s1_miss_diff(cell: str, algo: str, g1: str, g2: str, variant: str = "abgestimmt") -> tuple[float, float, float, int]:
    """Gepaarte Differenz g1 minus g2 des fehlenden Anteils, nur Instanzen, in denen beide Gruppen nicht leer sind: (Mittel, SE, z, n)."""
    d = s1_cell(cell)["algos"][algo][variant]["miss"]
    a, b = _arr(d[g1]), _arr(d[g2])
    ok = ~np.isnan(a) & ~np.isnan(b)
    m, se, z = paired(a[ok] - b[ok])
    return m, se, z, int(ok.sum())


def s1_whole_share(cell: str, algo: str, variant: str = "abgestimmt") -> float:
    """Anteil der Läufe mit ganzer Front (Mittel der Instanz-Anteile; je Instanz gleich viele Läufe, also gleich dem Anteil aller Läufe)."""
    return float(np.mean(s1_values(cell, algo, variant, "whole")))


def s1_mean_seconds(cell: str, algo: str, variant: str = "abgestimmt") -> float:
    return float(np.mean(s1_values(cell, algo, variant, "sec")))


def s1_hv_ref_change(ref: str, cells=None, algos=("nsga2", "moead"), variants=("abgestimmt",)) -> tuple[float, float]:
    """Änderung des Hypervolumen-Verhältnisses (Referenz `ref` minus Nadir − 1), Minimum und Maximum über alle Instanz-Mittel der genannten Zellen, Verfahren, Einstellungen."""
    vals = []
    for c in cells or tables()["s1"]["cells"]:
        for a in algos:
            for v in variants:
                vals.extend((s1_values(c, a, v, f"hv:{ref}") - s1_values(c, a, v, "hv:nadir")).tolist())
    return float(min(vals)), float(max(vals))


# ------------------------------------------------------------------------------------------------------------ S2: Budget
def s2_rows(cell: str, algo: str) -> list[tuple[int, float, float, float, float]]:
    """[(Budget, Mittel, SE, Anteil der Läufe mit ganzer Front, mittlere Sekunden bis zum Zwischenstand)] aufsteigend."""
    d = tables()["s2"]["cells"][cell]["algos"][algo]
    out = []
    for ck in sorted(d["share"], key=int):
        m, se = mean_se(d["share"][ck])
        out.append((int(ck), m, se, float(d["whole"][ck]), float(d["sec"][ck])))
    return out


# ------------------------------------------------------------------------------------------------------------ S3/S4: größere n
def big_runs(table: str, n: int, fam: str, cfg: str | None = None) -> list[dict]:
    return [r for r in tables()[table]["runs"] if r["n"] == n and r["fam"] == fam and (cfg is None or r["cfg"] == cfg)]


def big_range(table: str, n: int, fam: str, ck: int) -> tuple[float, float, float, float, int]:
    """(Minimum, Maximum über alle Läufe, Mittel der Instanz-Mittel, SE über die Instanzen, Zahl der Läufe) beim Zwischenstand ck."""
    runs = big_runs(table, n, fam)
    vals = np.array([r["share"][str(ck)] for r in runs])
    per_inst = [np.mean([r["share"][str(ck)] for r in runs if r["inst"] == i]) for i in sorted({r["inst"] for r in runs})]
    m, se = mean_se(per_inst)
    return float(vals.min()), float(vals.max()), m, se, len(vals)


def big_secs(table: str, n: int, fam: str, ck: int) -> tuple[float, float]:
    s = [r["sec"][str(ck)] for r in big_runs(table, n, fam)]
    return float(min(s)), float(max(s))


def big_dp(table: str, n: int, fam: str) -> tuple[float, float, int, int]:
    """(kleinste, größte DP-Zeit je Instanz, kleinste, größte Frontgröße)."""
    per = {r["inst"]: (r["dp_sec"], r["P"]) for r in big_runs(table, n, fam)}
    t = [v[0] for v in per.values()]
    p = [v[1] for v in per.values()]
    return min(t), max(t), min(p), max(p)


def big_cfg_diff(table: str, n: int, fam: str, ck: int) -> tuple[float, float, int]:
    """Große Einstellung (N = 200, mut 0,25) minus Standard beim Zwischenstand ck: (Mittel, SE, Zahl der Instanzen mit positiver Differenz), Instanz-Mittel über die Zufalls-Seeds."""
    runs = big_runs(table, n, fam)
    d = []
    for i in sorted({r["inst"] for r in runs}):
        a = np.mean([r["share"][str(ck)] for r in runs if r["inst"] == i and r["cfg"] == "gross"])
        b = np.mean([r["share"][str(ck)] for r in runs if r["inst"] == i and r["cfg"] == "standard"])
        d.append(a - b)
    m, se = mean_se(d)
    return m, se, n_positive(d)


# ------------------------------------------------------------------------------------------------------------ S5: DP-Zeiten
def s5_rows(fam: str, n: int) -> list[dict]:
    return [r for r in tables()["s5"]["rows"] if r["fam"] == fam and r["n"] == n]


def s5_range(fam: str, n: int, key: str) -> tuple[float, float]:
    v = [r[key] for r in s5_rows(fam, n)]
    return float(min(v)), float(max(v))


def s5_ratio_range(fam: str, n: int, other: str) -> tuple[float, float]:
    """DP-Zeit durch Zeit des anderen Verfahrens (nsga2_sec oder moead_sec), je Instanz derselben Instanz, Minimum und Maximum."""
    r = [x["dp_sec"] / x[other] for x in s5_rows(fam, n)]
    return float(min(r)), float(max(r))


# ------------------------------------------------------------------------------------------------------------ S6: Auswahl
def s6_stats(fam: str, pct: int) -> dict:
    rows = tables()["s6"]["fam"][fam]
    P = np.array([r["P"] for r in rows], dtype=float)
    ko = np.array([r["k_opt"][str(pct)] for r in rows], dtype=float)
    kr = np.array([r["k_rang"][str(pct)] for r in rows], dtype=float)
    kb = _arr([r["k_bogen"][str(pct)] for r in rows])
    q = kr / ko
    qb = kb / ko
    m, se = mean_se(q)
    return {"P": float(P.mean()), "k_opt": float(ko.mean()), "k_rang": float(kr.mean()), "k_bogen": float(np.nanmean(kb)), "bogen_nie": int(np.isnan(kb).sum()),
            "q": m, "q_se": se, "q_ueber2": int((q > 2).sum()), "qb": float(np.nanmean(qb)) if (~np.isnan(qb)).any() else float("nan")}


def s6_spearman(fam: str | None, pct: int = 1) -> float:
    """Spearman-Korrelation (Variationskoeffizient der Lücken gegen k_rang / k_opt); fam None = beide Familien zusammen."""
    rows = [r for f in ([fam] if fam else ["neg", "unc"]) for r in tables()["s6"]["fam"][f]]
    cv = np.array([r["cv"] for r in rows])
    q = np.array([r["k_rang"][str(pct)] / r["k_opt"][str(pct)] for r in rows], dtype=float)
    return spearman(cv, q)


def _ranks_avg(x) -> np.ndarray:
    """Ränge 1..n, bei Gleichständen der mittlere Rang."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y) -> float:
    """Spearman-Rangkorrelation (Pearson-Korrelation der mittleren Ränge)."""
    return float(np.corrcoef(_ranks_avg(x), _ranks_avg(y))[0, 1])
