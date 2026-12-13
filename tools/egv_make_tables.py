"""Erzeuger der eingefrorenen Messtabellen `egv_tables.json` (Aufruf aus dem Demo-Ordner, mit dem Python des Test-venv; OMP_NUM_THREADS=1).

    python tools/egv_make_tables.py tune|s1|s2|s3|s4|s5|live|s6|pos|all      # Phase messen und in egv_tables.json eintragen
    python tools/egv_make_tables.py --check <Phase> [--limit k]              # die ersten k Instanzen neu rechnen und mit der Datei vergleichen

ENTSCHEIDUNGSKRITERIEN (vor dem Lauf festgelegt, 2026-12-12; sie ändern sich durch das Ergebnis nicht):
* Wahrheit ist die exakte Front (DP; Aufzählung für n <= 20 und ε-Constraint im Test). „Gefunden“ = Frontpunkt steht im Archiv aller je gesehenen Vektoren.
* Beide Verfahren bekommen dieselben Hilfen: dieselbe Reparatur, dasselbe Archiv, dieselbe Zählung (Auswertungen), eine eigene, abgestimmte Einstellung (Raster unten)
  und die Standard-Einstellung. **Abgestimmt wird auf getrennten Instanzen (30000..) und Zufalls-Seeds (9000..)**, gemessen auf anderen (40000.. und 500000..).
  Je Verfahren bekommt jede Zelle die Einstellung mit dem höchsten mittleren Anteil gefundener Punkte; bei Gleichstand die erste im Raster.
* Aussagen über Unterschiede nur gepaart je Instanz (Instanz-Mittel über die Zufalls-Seeds, Differenz, Standardfehler über die Instanzen); „Unterschied“ heißt |z| > 2.
* Zähleinheiten nie vermischt: Auswertungen (inkl. Anfangspopulation), DP-Zustände, Sekunden (Wanduhr), Punkte der Front.
* Nichts wird nachträglich geschnitten: jede Phase läuft einmal; Abweichungen von der Erwartung des Plans stehen in der README unter „Befunde und Korrekturen“.
* Zeiten sind Wanduhr auf einem belasteten Rechner (andere Prozesse laufen mit): Verteilungen, keine Konstanten; kein Test hängt an ihnen.

Stichproben (nie in einer Tabelle gemischt): s1 Messung (4 Zellen x 20 Instanzen x 10 Zufalls-Seeds, 20 000 Auswertungen, beide Verfahren, beide Einstellungen);
s2 Budget (8 Instanzen x 5 andere Zufalls-Seeds; NSGA-II bis 200 000, MOEA/D bis 100 000); s3 n = 100 (6 Instanzen x 2 Zufalls-Seeds x 2 Einstellungen, NSGA-II bis 500 000);
s4 n = 70 und 150 (2 Instanzen x 2 x 2), dazu n = 200 und 300 (je eine Instanz); s5 DP-Zeiten je Instanz; live Sekunden je Lauf; s6 Auswahl (je Familie 20 Instanzen); pos Gegenprobe."""

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import egv_select as S  # noqa: E402
from egv_data import make_instance  # noqa: E402
from egv_evo import STANDARD, Problem, run  # noqa: E402
from egv_truth import dp_front, found_mask, group_masks, hypervolume, reference_points  # noqa: E402

TABLES = ROOT / "egv_tables.json"
CELLS = [("unc", 100, 50), ("neg", 10, 50), ("neg", 100, 30), ("neg", 100, 50)]
BUDGET = 20000
TUNE_INST, TUNE_SEEDS = 4, 3
MEAS_INST, MEAS_SEEDS = 20, 10
NSGA_GRID = [{"N": N, "mut": m} for N in (20, 50, 100, 200, 400) for m in (0.1, 0.25, 0.5, 1.0, 2.0)]
MOEAD_GRID = [{"N": N, "T": T, "mut": m} for (N, T) in ((20, 5), (20, 10), (50, 5), (50, 20), (100, 10), (100, 20), (200, 20)) for m in (0.1, 0.25, 0.5, 1.0, 2.0)]
GRIDS = {"nsga2": NSGA_GRID, "moead": MOEAD_GRID}
N100_CFGS = {"standard": {"N": 100, "mut": 1.0}, "gross": {"N": 200, "mut": 0.25}}
GROUPS = ("unterstuetzt", "nicht_unterstuetzt", "drittel1", "drittel2", "drittel3", "mitte_nicht_unterstuetzt", "rand_nicht_unterstuetzt", "randpunkte")
T0 = time.time()


def cell_key(c) -> str:
    return f"{c[0]}_{c[1]}_{c[2]}"


def log(*a):
    print(f"[{time.time() - T0:7.0f} s]", *a, flush=True)


def load() -> dict:
    return json.loads(TABLES.read_text(encoding="utf-8")) if TABLES.exists() else {}


def save(key: str, value) -> None:
    data = load()
    data[key] = value
    TABLES.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def nn(x):
    """NaN als None (JSON)."""
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


# --------------------------------------------------------------------------------------------------------------------------- Abstimmung
def tune() -> None:
    out = {"meta": {"instanzen": f"30000..{30000 + TUNE_INST - 1}", "zufalls_seeds": "9000 + 17*i + s", "n_seeds": TUNE_SEEDS, "budget": BUDGET,
                    "bedingung": "Abstimmraster auf getrennten Instanzen und Zufalls-Seeds; Rauschen des Scores nicht gemessen (4 Instanzen x 3 Zufalls-Seeds)"}, "cells": {}}
    for fam, R, n in CELLS:
        key = cell_key((fam, R, n))
        insts = [make_instance(n, fam, R, 30000 + i) for i in range(TUNE_INST)]
        fronts = [dp_front(i)[0] for i in insts]
        probs = [Problem(i) for i in insts]
        cell = {"P": [len(F) for F in fronts], "algos": {}}
        for algo in ("nsga2", "moead"):
            scores = []
            for cfg in GRIDS[algo]:
                fr = []
                for i in range(TUNE_INST):
                    for s in range(TUNE_SEEDS):
                        res = run(algo, probs[i], cfg, BUDGET, 9000 + 17 * i + s)
                        assert res.evals == BUDGET
                        fr.append(float(found_mask(fronts[i], res.archive).mean()))
                scores.append({"cfg": cfg, "score": float(np.mean(fr))})
                log(key, algo, cfg, f"Anteil {np.mean(fr):.3f}")
            best = scores[int(np.argmax([s["score"] for s in scores]))]  # np.argmax: erste bei Gleichstand
            cell["algos"][algo] = {"best": best["cfg"], "score": best["score"], "all": scores}
            log("BESTE", key, algo, best)
        out["cells"][key] = cell
        save("tune", out)


def tuned_cfg(tab: dict, key: str, algo: str, variant: str) -> dict:
    return STANDARD[algo] if variant == "standard" else tab["tune"]["cells"][key]["algos"][algo]["best"]


# --------------------------------------------------------------------------------------------------------------------------- S1 Messung
def run_metrics(F, groups, refs, hv_f, archive):
    m = found_mask(F, archive)
    rec = {"share": float(m.mean()), "whole": bool(m.all()), "hv": {k: hypervolume(archive, refs[k]) / hv_f[k] for k in refs}}
    rec["miss"] = {g: (None if not groups[g].any() else float(1 - m[groups[g]].mean())) for g in GROUPS}
    return rec


def cell_instance_metrics(algo, cfg, fam, R, n, i, truth, seeds, budget=BUDGET, inst_seed0=40000, seed_fn=lambda i, s: 500000 + 31 * i + s):
    """Instanz-Mittel über die Zufalls-Seeds: Anteil, Anteil der Läufe mit ganzer Front, HV-Verhältnisse (3 Referenzpunkte), fehlender Anteil je Gruppe, Sekunden je Lauf."""
    inst = make_instance(n, fam, R, inst_seed0 + i)
    F, groups, refs, hv_f = truth
    prob = Problem(inst)
    recs, secs = [], []
    for s in range(seeds):
        res = run(algo, prob, cfg, budget, seed_fn(i, s))
        assert res.evals == budget
        recs.append(run_metrics(F, groups, refs, hv_f, res.archive))
        secs.append(res.seconds)
    out = {"share": float(np.mean([r["share"] for r in recs])), "whole": float(np.mean([r["whole"] for r in recs])), "sec": float(np.mean(secs)),
           "hv": {k: float(np.mean([r["hv"][k] for r in recs])) for k in refs}, "miss": {}}
    for g in GROUPS:
        vals = [r["miss"][g] for r in recs if r["miss"][g] is not None]
        out["miss"][g] = float(np.mean(vals)) if vals else None
    return out


def instance_truth(fam, R, n, seed):
    inst = make_instance(n, fam, R, seed)
    F, counts = dp_front(inst)
    refs = reference_points(F)
    return F, group_masks(F), refs, {k: hypervolume(F, refs[k]) for k in refs}, counts


def s1(limit_inst=MEAS_INST, cells=CELLS, write=True):
    tab = load()
    out = {"meta": {"instanzen": "40000..40019", "zufalls_seeds": "500000 + 31*i + s", "n_seeds": MEAS_SEEDS, "budget": BUDGET,
                    "bedingung": "20 Instanzen x 10 Zufalls-Seeds je Zelle, 20 000 Auswertungen, abgestimmte Einstellung auf getrennten Instanzen (tune) und Standard-Einstellung"}, "cells": {}}
    for c in cells:
        fam, R, n = c
        key = cell_key(c)
        truths = [instance_truth(fam, R, n, 40000 + i) for i in range(limit_inst)]
        cell = {"P": [len(t[0]) for t in truths], "dp_peak": [max(t[4]) for t in truths], "cfg": {}, "algos": {}}
        for algo in ("nsga2", "moead"):
            cell["algos"][algo] = {}
            cell["cfg"][algo] = {}
            for variant in ("abgestimmt", "standard"):
                cfg = tuned_cfg(tab, key, algo, variant)
                cell["cfg"][algo][variant] = cfg
                rows = [cell_instance_metrics(algo, cfg, fam, R, n, i, truths[i][:4], MEAS_SEEDS) for i in range(limit_inst)]
                cell["algos"][algo][variant] = {
                    "share": [r["share"] for r in rows], "whole": [r["whole"] for r in rows], "sec": [r["sec"] for r in rows],
                    "hv": {k: [r["hv"][k] for r in rows] for k in rows[0]["hv"]}, "miss": {g: [r["miss"][g] for r in rows] for g in GROUPS}}
                log(key, algo, variant, cfg, f"Anteil {np.mean([r['share'] for r in rows]):.3f}")
        out["cells"][key] = cell
        if write:
            save("s1", out)
    return out


# --------------------------------------------------------------------------------------------------------------------------- S2 Budget
S2_CK = {"nsga2": (20000, 50000, 100000, 200000), "moead": (20000, 50000, 100000)}


def s2():
    tab = load()
    out = {"meta": {"instanzen": "40000..40007", "zufalls_seeds": "700000 + 31*i + s", "n_seeds": 5,
                    "bedingung": "abgestimmte Einstellung; ein Lauf je Zufalls-Seed mit Zwischenständen (NSGA-II bis 200 000, MOEA/D bis 100 000 Auswertungen)"}, "cells": {}}
    for fam, R, n in CELLS:
        key = cell_key((fam, R, n))
        cell = {"algos": {}}
        truths = [instance_truth(fam, R, n, 40000 + i) for i in range(8)]
        for algo in ("nsga2", "moead"):
            ck = S2_CK[algo]
            cfg = tuned_cfg(tab, key, algo, "abgestimmt")
            share = {str(c): [] for c in ck}
            whole = {str(c): [] for c in ck}
            secs = {str(c): [] for c in ck}
            for i in range(8):
                prob = Problem(make_instance(n, fam, R, 40000 + i))
                F = truths[i][0]
                per = {str(c): [] for c in ck}
                for s in range(5):
                    res = run(algo, prob, cfg, ck[-1], 700000 + 31 * i + s, ckpts=ck)
                    for c in ck:
                        m = found_mask(F, res.snaps[c])
                        per[str(c)].append(float(m.mean()))
                        whole[str(c)].append(bool(m.all()))
                        secs[str(c)].append(res.times[c])
                for c in ck:
                    share[str(c)].append(float(np.mean(per[str(c)])))
            cell["algos"][algo] = {"cfg": cfg, "share": share, "whole": {c: float(np.mean(v)) for c, v in whole.items()}, "sec": {c: float(np.mean(v)) for c, v in secs.items()}}
            log("s2", key, algo, {c: round(float(np.mean(v)), 3) for c, v in share.items()})
        out["cells"][key] = cell
        save("s2", out)


# --------------------------------------------------------------------------------------------------------------------------- S3 / S4: größere n
def big_n(n, fams, n_inst, n_seeds, ck, inst0=90000, seed0=800000):
    recs = []
    for fam in fams:
        for i in range(n_inst):
            inst = make_instance(n, fam, 100, inst0 + i)
            t = time.perf_counter()
            F, counts = dp_front(inst)
            t_dp = time.perf_counter() - t
            prob = Problem(inst)
            for name, cfg in N100_CFGS.items():
                for s in range(n_seeds):
                    res = run("nsga2", prob, cfg, ck[-1], seed0 + 31 * i + s + (0 if name == "standard" else 7), ckpts=ck)
                    rec = {"n": n, "fam": fam, "inst": i, "cfg": name, "seed": s, "P": len(F), "dp_sec": t_dp, "dp_peak": max(counts),
                           "share": {str(c): float(found_mask(F, res.snaps[c]).mean()) for c in ck}, "sec": {str(c): res.times[c] for c in ck}}
                    recs.append(rec)
            log("n", n, fam, i, "Front", len(F), f"DP {t_dp:.1f} s", {k: round(v, 3) for k, v in recs[-1]["share"].items()})
    return recs


def s3():
    recs = big_n(100, ("neg", "unc"), 6, 2, (20000, 100000, 500000))
    save("s3", {"meta": {"instanzen": "90000..90005 je Familie", "zufalls_seeds": "800000 + 31*i + s (+7 bei der großen Einstellung)", "einstellungen": N100_CFGS,
                         "bedingung": "NSGA-II, 6 Instanzen x 2 Zufalls-Seeds x 2 Einstellungen, Einstellungen NICHT für n = 100 oder 500 000 abgestimmt; R = 100"}, "runs": recs})


def s4():
    recs = []
    for n in (70, 150):
        recs += big_n(n, ("neg",), 2, 2, (20000, 100000, 500000))
    save("s4", {"meta": {"instanzen": "90000, 90001", "bedingung": "NSGA-II, neg R = 100, 2 Instanzen x 2 Zufalls-Seeds x 2 Einstellungen: nur Hinweis, keine Standardfehler"}, "runs": recs})
    big = []
    for n in (200, 300):
        big += big_n(n, ("neg",), 1, 2, (20000, 100000, 500000))
        save("s4b", {"meta": {"instanzen": "90000", "bedingung": "NSGA-II, neg R = 100, EINE Instanz je n x 2 Zufalls-Seeds x 2 Einstellungen: nur Hinweis"}, "runs": big})


# --------------------------------------------------------------------------------------------------------------------------- S5 Zeiten, live
def median_time(fn, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def s5():
    tab = load()
    out = {"meta": {"instanzen": "5000.. (n = 50: 5 je Familie; n = 100: 4 je Familie)", "bedingung": "Wanduhr auf belastetem Rechner; DP: Median von 5 (n = 50) bzw. 3 (n = 100) Wiederholungen je Instanz; Evolution: ein Lauf je Instanz, abgestimmte Einstellung der Zelle"}, "rows": []}
    for (fam, R), n, n_inst, reps, cell in ((("unc", 100), 50, 5, 5, "unc_100_50"), (("neg", 100), 50, 5, 5, "neg_100_50"), (("unc", 100), 100, 4, 3, "unc_100_50"), (("neg", 100), 100, 4, 3, "neg_100_50")):
        for i in range(n_inst):
            inst = make_instance(n, fam, R, 5000 + i)
            holder = {}
            t_dp = median_time(lambda: holder.update(F=dp_front(inst)), reps)
            F, counts = holder["F"]
            prob = Problem(inst)
            row = {"fam": fam, "R": R, "n": n, "inst": i, "P": len(F), "dp_sec": t_dp, "dp_peak": max(counts), "dp_states_total": int(sum(counts))}
            for algo in ("nsga2", "moead"):
                cfg = tuned_cfg(tab, cell, algo, "abgestimmt")
                res = run(algo, prob, cfg, 20000, 123000 + i)
                row[algo + "_sec"] = res.seconds
                row[algo + "_share"] = float(found_mask(F, res.archive).mean())
            out["rows"].append(row)
            log("s5", row["fam"], n, i, f"DP {t_dp:.2f} s, Front {len(F)}, NSGA-II {row['nsga2_sec']:.2f} s, MOEA/D {row['moead_sec']:.2f} s")
    for n, inst_ids in ((70, (0, 1)), (150, (0, 1))):
        for i in inst_ids:
            inst = make_instance(n, "neg", 100, 5000 + i)
            t = time.perf_counter()
            F, counts = dp_front(inst)
            out["rows"].append({"fam": "neg", "R": 100, "n": n, "inst": i, "P": len(F), "dp_sec": time.perf_counter() - t, "dp_peak": max(counts), "dp_states_total": int(sum(counts))})
            log("s5", "neg", n, i, f"DP {out['rows'][-1]['dp_sec']:.2f} s")
    save("s5", out)


def live():
    """Sekunden je Lauf bei n = 50 (Instanz 5000, Median von 3 Läufen) für die Hochrechnung der Live-Zeiten in der App."""
    tab = load()
    out = {"meta": {"bedingung": "n = 50, Instanz 5000, Median von 3 Läufen, Wanduhr auf belastetem Rechner", "budgets": [20000, 50000, 100000, 200000]}, "sec": {}}
    for fam, R, n in CELLS:
        if n != 50:
            continue
        key = cell_key((fam, R, n))
        prob = Problem(make_instance(50, fam, R, 5000))
        out["sec"][key] = {}
        for algo in ("nsga2", "moead"):
            out["sec"][key][algo] = {}
            for variant in ("abgestimmt", "standard"):
                cfg = tuned_cfg(tab, key, algo, variant)
                out["sec"][key][algo][variant] = {}
                for b in (20000, 50000, 100000, 200000):
                    if algo == "moead" and b > 100000:
                        continue
                    out["sec"][key][algo][variant][str(b)] = median_time(lambda: run(algo, prob, cfg, b, 77), 3)
                log("live", key, algo, variant, out["sec"][key][algo][variant])
    save("live", out)


# --------------------------------------------------------------------------------------------------------------------------- S6 Auswahl
def s6():
    out = {"meta": {"instanzen": "80000..80019 je Familie", "bedingung": "n = 50, R = 100, ε additiv auf die Spannweite normiert; Optimum = gierige Intervall-Überdeckung; gleichmäßig nach Rang und nach Bogenlänge"}, "fam": {}}
    for fam in ("neg", "unc"):
        rows = []
        for i in range(20):
            F = dp_front(make_instance(50, fam, 100, 80000 + i))[0]
            rows.append({"P": len(F), "cv": S.segment_cv(F), "k_opt": {str(p): S.k_opt(F, p) for p in (1, 2, 5)},
                         "k_rang": {str(p): S.first_k(F, p, "rang") for p in (1, 2, 5)}, "k_bogen": {str(p): S.first_k(F, p, "bogen") for p in (1, 2, 5)}})
        out["fam"][fam] = rows
        log("s6", fam, "Front Mittel", np.mean([r["P"] for r in rows]))
    save("s6", out)


def pos():
    """Gegenprobe gleichläufig: Frontgröße und gefundener Anteil (NSGA-II Standard, 20 000), n = 50, 20 Instanzen x 10 Zufalls-Seeds."""
    rows = []
    for i in range(MEAS_INST):
        t = instance_truth("pos", 100, 50, 40000 + i)
        r = cell_instance_metrics("nsga2", STANDARD["nsga2"], "pos", 100, 50, i, t[:4], MEAS_SEEDS)
        rows.append({"P": len(t[0]), "share": r["share"], "whole": r["whole"]})
    save("pos", {"meta": {"bedingung": "pos R = 100, n = 50, Instanzen 40000..40019, NSGA-II Standard (N = 100, mut = 1,0/n), 10 Zufalls-Seeds, 20 000 Auswertungen"}, "rows": rows})
    log("pos", "Front", [r["P"] for r in rows], "Anteil", np.mean([r["share"] for r in rows]))


PHASES = {"tune": tune, "s1": s1, "s2": s2, "s3": s3, "pos": pos, "live": live, "s6": s6, "s5": s5, "s4": s4}


def check(phase: str, limit: int = 1) -> list[str]:
    """Rechnet die ersten `limit` Instanzen der Phase s1 (Zelle neg_100_30) neu und liefert Abweichungen vom Stand der Datei (leer = stimmt überein)."""
    if phase != "s1":
        raise SystemExit("--check ist für die Phase s1 vorgesehen (die übrigen Phasen sind zu teuer für eine Wiederholung)")
    tab = load()
    c = ("neg", 100, 30)
    key = cell_key(c)
    msgs = []
    for i in range(limit):
        t = instance_truth(c[0], c[1], c[2], 40000 + i)
        if len(t[0]) != tab["s1"]["cells"][key]["P"][i]:
            msgs.append(f"Frontgröße Instanz {i}: {len(t[0])} statt {tab['s1']['cells'][key]['P'][i]}")
        cfg = tab["s1"]["cells"][key]["cfg"]["nsga2"]["abgestimmt"]
        r = cell_instance_metrics("nsga2", cfg, c[0], c[1], c[2], i, t[:4], MEAS_SEEDS)
        old = tab["s1"]["cells"][key]["algos"]["nsga2"]["abgestimmt"]["share"][i]
        if abs(r["share"] - old) > 1e-9:
            msgs.append(f"Anteil Instanz {i}: {r['share']:.6f} statt {old:.6f}")
    return msgs


def main(argv):
    if argv and argv[0] == "--check":
        phase = argv[1] if len(argv) > 1 else "s1"
        lim = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else 1
        msgs = check(phase, lim)
        print("\n".join(msgs) if msgs else f"Phase {phase}: die ersten {lim} Instanzen stimmen mit der Datei überein")
        return 1 if msgs else 0
    names = list(PHASES) if argv == ["all"] else argv
    for name in names:
        log("Phase", name)
        PHASES[name]()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
