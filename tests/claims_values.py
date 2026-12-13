"""Alle Zahlen der README (und der festen Aussagen), unabhängig von `egv_tables.py` direkt aus den Rohwerten in `egv_tables.json` neu gerechnet (numpy, eigene Formeln).

`claims()` liefert Name -> Text in deutscher Schreibweise; `tests/test_claims.py` prüft, dass jeder dieser Texte in der README steht, und die README ruft keine Zahl auf, die hier fehlt."""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CELLS = ["unc_100_50", "neg_10_50", "neg_100_30", "neg_100_50"]
ALGOS = ["nsga2", "moead"]


def load() -> dict:
    return json.loads((ROOT / "egv_tables.json").read_text(encoding="utf-8"))


def d(x: float, k: int = 3) -> str:
    return f"{x:.{k}f}".replace(".", ",")


def pc(x: float, k: int = 1) -> str:
    return f"{100 * x:.{k}f}".replace(".", ",") + " %"


def se_of(a) -> float:
    a = np.asarray(a, float)
    return float(a.std(ddof=1) / math.sqrt(len(a)))


def pair(a, b):
    """Differenz a - b je Instanz: Mittel, SE, z, Zahl der Instanzen mit a vorn."""
    dd = np.asarray(a, float) - np.asarray(b, float)
    m, se = float(dd.mean()), se_of(dd)
    return m, se, (m / se if se else 0.0), int((dd > 0).sum())


def claims() -> dict[str, str]:
    t = load()
    out: dict[str, str] = {}
    s1 = t["s1"]["cells"]
    for c in CELLS:
        cell = s1[c]
        out[f"P_{c}"] = d(float(np.mean(cell["P"])), 1)
        for a in ALGOS:
            for v in ("abgestimmt", "standard"):
                sh = np.asarray(cell["algos"][a][v]["share"], float)
                out[f"share_{c}_{a}_{v}"] = d(float(sh.mean()))
                out[f"se_{c}_{a}_{v}"] = d(se_of(sh))
                out[f"whole_{c}_{a}_{v}"] = pc(float(np.mean(cell["algos"][a][v]["whole"])), 1)
        for v in ("abgestimmt", "standard"):
            m, se, z, npos = pair(cell["algos"]["nsga2"][v]["share"], cell["algos"]["moead"][v]["share"])
            out[f"pair_{c}_{v}_diff"], out[f"pair_{c}_{v}_se"], out[f"pair_{c}_{v}_z"], out[f"pair_{c}_{v}_npos"] = d(m), d(se), d(z, 1), str(npos)
            hn, hm = cell["algos"]["nsga2"][v]["hv"]["nadir"], cell["algos"]["moead"][v]["hv"]["nadir"]
            m2, se2, z2, npos2 = pair(hn, hm)
            out[f"hvpair_{c}_{v}_diff"], out[f"hvpair_{c}_{v}_se"], out[f"hvpair_{c}_{v}_z"] = d(m2, 4), d(se2, 4), d(z2, 1)
            disc = int((np.sign(np.asarray(cell["algos"]["nsga2"][v]["share"]) - np.asarray(cell["algos"]["moead"][v]["share"])) != np.sign(np.asarray(hn) - np.asarray(hm))).sum())
            out[f"discordant_{c}_{v}"] = str(disc)
        for a in ALGOS:
            m, se, z, _ = pair(cell["algos"][a]["abgestimmt"]["share"], cell["algos"][a]["standard"]["share"])
            out[f"tuned_minus_std_{c}_{a}_diff"], out[f"tuned_minus_std_{c}_{a}_z"] = d(m), d(z, 1)
            miss = cell["algos"][a]["abgestimmt"]["miss"]
            for g in ("randpunkte", "drittel2"):
                out[f"miss_{c}_{a}_{g}"] = d(float(np.mean([x for x in miss[g] if x is not None])))
            nu = np.array([(x, y) for x, y in zip(miss["nicht_unterstuetzt"], miss["unterstuetzt"]) if x is not None and y is not None], float)
            m3, se3 = float((nu[:, 0] - nu[:, 1]).mean()), se_of(nu[:, 0] - nu[:, 1])
            out[f"support_{c}_{a}_diff"], out[f"support_{c}_{a}_z"] = d(m3), d(m3 / se3, 1)
            out[f"hv_{c}_{a}"] = d(float(np.mean(cell["algos"][a]["abgestimmt"]["hv"]["nadir"])), 4)
        out[f"cfg_{c}_nsga2"] = json.dumps(t["tune"]["cells"][c]["algos"]["nsga2"]["best"])
    # Referenzpunkte
    for ref in ("fern01", "fern10"):
        vals = [x - y for c in CELLS for a in ALGOS for x, y in zip(s1[c]["algos"][a]["abgestimmt"]["hv"][ref], s1[c]["algos"][a]["abgestimmt"]["hv"]["nadir"])]
        out[f"ref_{ref}_min"], out[f"ref_{ref}_max"] = d(min(vals), 4), d(max(vals), 4)
    allhv = [x for c in CELLS for a in ALGOS for x in s1[c]["algos"][a]["abgestimmt"]["hv"]["nadir"]]
    out["hv_min"], out["hv_max"] = d(min(allhv), 4), d(max(allhv), 4)
    # S2 Budget
    for c in CELLS:
        for a in ALGOS:
            dd = t["s2"]["cells"][c]["algos"][a]
            for ck, v in dd["share"].items():
                out[f"s2_{c}_{a}_{ck}"] = d(float(np.mean(v)))
            last = max(dd["whole"], key=int)
            out[f"s2_{c}_{a}_whole"] = pc(dd["whole"][last], 1)
    # S3/S4
    for name, ns in (("s3", (100,)), ("s4", (70, 150)), ("s4b", (200, 300))):
        if name not in t:
            continue
        for n in ns:
            for fam in ("neg", "unc"):
                runs = [r for r in t[name]["runs"] if r["n"] == n and r["fam"] == fam]
                if not runs:
                    continue
                insts = sorted({r["inst"] for r in runs})
                out[f"{name}_{n}_{fam}_P"] = f"{min(r['P'] for r in runs)} bis {max(r['P'] for r in runs)}"
                for ck in ("20000", "100000", "500000"):
                    v = [r["share"][ck] for r in runs]
                    per = [np.mean([r["share"][ck] for r in runs if r["inst"] == i]) for i in insts]
                    out[f"{name}_{n}_{fam}_{ck}_range"] = f"{d(min(v), 2)} bis {d(max(v), 2)}"
                    if len(insts) > 1:
                        out[f"{name}_{n}_{fam}_{ck}_mean"] = f"{d(float(np.mean(per)), 3)} ± {d(se_of(per), 3)}"
                dps = {r["inst"]: r["dp_sec"] for r in runs}
                out[f"{name}_{n}_{fam}_dp"] = f"{d(min(dps.values()), 1)} bis {d(max(dps.values()), 1)} s"
                out[f"{name}_{n}_{fam}_runs"] = str(len(runs))
    # S5
    for fam, n in (("unc", 50), ("neg", 50), ("unc", 100), ("neg", 100), ("neg", 70), ("neg", 150)):
        rows = [r for r in t["s5"]["rows"] if r["fam"] == fam and r["n"] == n]
        out[f"s5_{fam}_{n}_dp"] = f"{d(min(r['dp_sec'] for r in rows), 2)} bis {d(max(r['dp_sec'] for r in rows), 2)} s"
        out[f"s5_{fam}_{n}_P"] = f"{min(r['P'] for r in rows)} bis {max(r['P'] for r in rows)}"
        if "nsga2_sec" in rows[0]:
            out[f"s5_{fam}_{n}_nsga2"] = f"{d(min(r['nsga2_sec'] for r in rows), 2)} bis {d(max(r['nsga2_sec'] for r in rows), 2)} s"
            out[f"s5_{fam}_{n}_moead"] = f"{d(min(r['moead_sec'] for r in rows), 2)} bis {d(max(r['moead_sec'] for r in rows), 2)} s"
            q = [r["dp_sec"] / r["nsga2_sec"] for r in rows]
            out[f"s5_{fam}_{n}_ratio_nsga2"] = f"{d(min(q), 2)} bis {d(max(q), 2)}"
            q = [r["dp_sec"] / r["moead_sec"] for r in rows]
            out[f"s5_{fam}_{n}_ratio_moead"] = f"{d(min(q), 2)} bis {d(max(q), 2)}"
    # S6
    for fam in ("neg", "unc"):
        rows = t["s6"]["fam"][fam]
        out[f"s6_{fam}_P"] = d(float(np.mean([r["P"] for r in rows])), 1)
        for p in ("1", "2", "5"):
            ko = np.array([r["k_opt"][p] for r in rows], float)
            kr = np.array([r["k_rang"][p] for r in rows], float)
            out[f"s6_{fam}_{p}_factor"] = d(float((kr / ko).mean()), 2)
            out[f"s6_{fam}_{p}_kopt"] = d(float(ko.mean()), 1)
            out[f"s6_{fam}_{p}_krang"] = d(float(kr.mean()), 1)
            out[f"s6_{fam}_{p}_bogen_nie"] = str(sum(r["k_bogen"][p] is None for r in rows))
        cv = np.array([r["cv"] for r in rows])
        q = np.array([r["k_rang"]["1"] / r["k_opt"]["1"] for r in rows])
        out[f"s6_{fam}_cv"] = d(float(cv.mean()), 2)
        out[f"s6_{fam}_rho"] = d(_spearman(cv, q), 2)
    allr = t["s6"]["fam"]["neg"] + t["s6"]["fam"]["unc"]
    out["s6_both_rho"] = d(_spearman(np.array([r["cv"] for r in allr]), np.array([r["k_rang"]["1"] / r["k_opt"]["1"] for r in allr])), 2)
    # pos
    out["pos_P"] = d(float(np.mean([r["P"] for r in t["pos"]["rows"]])), 1)
    out["pos_share"] = pc(float(np.mean([r["share"] for r in t["pos"]["rows"]])), 1)
    out.update(_derived(t))
    return out


def _derived(t: dict) -> dict[str, str]:
    """Zusammenfassungen (Spannen, Zählungen, Wahrheitswerte), die die README in Sätzen nennt."""
    o: dict[str, str] = {}
    s1 = t["s1"]["cells"]

    def cell_means(a, v):
        return [float(np.mean(s1[c]["algos"][a][v]["share"])) for c in CELLS]

    o["range_share_nsga2_abg"] = f"{d(min(cell_means('nsga2', 'abgestimmt')))} bis {d(max(cell_means('nsga2', 'abgestimmt')))}"
    o["range_share_moead_abg"] = f"{d(min(cell_means('moead', 'abgestimmt')))} bis {d(max(cell_means('moead', 'abgestimmt')))}"
    n50 = [float(np.mean(s1[c]["algos"][a]["abgestimmt"]["share"])) for c in CELLS if not c.endswith("_30") for a in ALGOS]
    o["range_share_n50_abg"] = f"{d(min(n50))} bis {d(max(n50))}"
    allshare = cell_means("nsga2", "abgestimmt") + cell_means("moead", "abgestimmt")
    o["range_share_abg_all"] = f"{d(min(allshare))} bis {d(max(allshare))}"
    wh = [float(np.mean(s1[c]["algos"]["nsga2"]["abgestimmt"]["whole"])) for c in CELLS]
    o["range_whole_nsga2_abg"] = f"{pc(min(wh))} bis {pc(max(wh))}"
    secs = [float(np.mean(s1[c]["algos"]["nsga2"][v]["sec"])) for c in CELLS for v in ("abgestimmt", "standard")]
    o["s1_nsga2_sec"] = f"{d(min(secs), 2)} bis {d(max(secs), 2)} s"
    # Lage der fehlenden Punkte
    mitte_seltener = all(np.mean([x for x in s1[c]["algos"][a]["abgestimmt"]["miss"]["drittel2"] if x is not None]) < np.mean([x for x in s1[c]["algos"][a]["abgestimmt"]["miss"]["randpunkte"] if x is not None]) for c in CELLS for a in ALGOS)
    o["mitte_seltener_alle"] = "ja" if mitte_seltener else "nein"
    zs = []
    for c in CELLS:
        for a in ALGOS:
            m = s1[c]["algos"][a]["abgestimmt"]["miss"]
            nu = np.array([(x, y) for x, y in zip(m["nicht_unterstuetzt"], m["unterstuetzt"]) if x is not None and y is not None], float)
            dd = nu[:, 0] - nu[:, 1]
            zs.append(abs(dd.mean() / se_of(dd)) > 2)
    o["n_support_over2"] = str(sum(zs))
    n_t = 0
    for c in CELLS:
        for a in ALGOS:
            dd = np.asarray(s1[c]["algos"][a]["abgestimmt"]["share"]) - np.asarray(s1[c]["algos"][a]["standard"]["share"])
            n_t += abs(dd.mean() / se_of(dd)) > 2 if se_of(dd) > 0 else 0
    o["n_tuned_over2"] = str(n_t)
    # Budget (S2)
    s2 = t["s2"]["cells"]
    sec20 = [s2[c]["algos"]["nsga2"]["sec"]["20000"] for c in CELLS]
    sec200 = [s2[c]["algos"]["nsga2"]["sec"]["200000"] for c in CELLS]
    o["s2_nsga2_sec_20000"] = f"{d(min(sec20), 2)} bis {d(max(sec20), 2)} s"
    o["s2_nsga2_sec_200000"] = f"{d(min(sec200), 2)} bis {d(max(sec200), 2)} s"
    m100 = [float(np.mean(s2[c]["algos"]["moead"]["share"]["100000"])) for c in CELLS]
    o["s2_moead_100000_range"] = f"{d(min(m100))} bis {d(max(m100))}"
    w200 = [s2[c]["algos"]["nsga2"]["whole"]["200000"] for c in CELLS]
    o["s2_nsga2_whole_range"] = f"{pc(min(w200))} bis {pc(max(w200))}"
    # größeres n
    for name, n, fam in (("s3", 100, "neg"), ("s3", 100, "unc"), ("s4", 150, "neg"), ("s4b", 300, "neg")):
        if name in t:
            runs = [r for r in t[name]["runs"] if r["n"] == n and r["fam"] == fam]
            sc = [r["sec"]["500000"] for r in runs]
            o[f"{name}_{n}_{fam}_500000_sec"] = f"{d(min(sc), 1)} bis {d(max(sc), 1)} s"
    runs = [r for r in t["s3"]["runs"] if r["fam"] == "neg"]
    o["s3_neg_keine_ganze_front"] = "ja" if all(r["share"]["500000"] < 1.0 for r in runs) else "nein"
    q = [r["dp_sec"] / r["nsga2_sec"] for r in t["s5"]["rows"] if r["n"] == 100 and "nsga2_sec" in r]
    o["s5_n100_ratio_nsga2_all"] = f"{d(min(q), 2)} bis {d(max(q), 2)}"
    o["s5_n50_ratio_moead_max"] = d(max(r["dp_sec"] / r["moead_sec"] for r in t["s5"]["rows"] if r["n"] == 50 and "moead_sec" in r), 2)
    sh20 = [r["share"]["20000"] for r in t["s3"]["runs"]]
    o["s3_20000_all_range"] = f"{d(min(sh20), 2)} bis {d(max(sh20), 2)}"
    # Population (Raster)
    for a in ALGOS:
        ratios = [t["tune"]["cells"][c]["algos"][a]["best"]["N"] / float(np.mean(t["tune"]["cells"][c]["P"])) for c in CELLS]
        o[f"pop_ratio_{a}"] = f"{d(min(ratios), 2)} bis {d(max(ratios), 2)}"
    return o


def _rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def _spearman(a, b) -> float:
    ra, rb = _rank(a), _rank(b)
    return float(((ra - ra.mean()) * (rb - rb.mean())).sum() / math.sqrt(((ra - ra.mean()) ** 2).sum() * ((rb - rb.mean()) ** 2).sum()))


if __name__ == "__main__":
    for k, v in claims().items():
        print(f"{k} = {v}")
