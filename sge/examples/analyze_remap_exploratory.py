#!/usr/bin/env python3
"""
Análisis EXPLORATORIO (NO prerregistrado) sobre la confirmación del estudio de re-mapeo, pedido en la
revisión interna del artículo GECCO (2026-12-01). No modifica examples/analyze_remap_study.py; reutiliza
sus reglas R1-R6 (clase Data, EPS = 1e-6) para que las cifras sean comparables con las del artículo.

  X1 (B1) Entropía igualada. PSGE-PP frente a PSGE con un lambda menor y entropía final parecida.
      a) Pares fijados desde las medianas globales de la Tabla 2 del artículo (antes de ver estos datos):
         PP 0,05 (H 0,64) vs PSGE 0,02 (H 0,65); PP 0,1 (H 0,60) vs PSGE 0,02 (H 0,65);
         PP 0,1 (H 0,60) vs PSGE 0,05 (H 0,50) (PSGE más concentrado: referencia).
      b) Emparejamiento por celda: para cada celda y lambda de PP, el nivel de PSGE (lambda > 0) con la
         entropía mediana más próxima en esa celda; efecto medio sobre los 5 lambdas de PP.
      Efecto por benchmark: media robusta sobre celdas de la mediana de log-ratios emparejados por semilla
      de datos (como H-C1). Wilcoxon exacto unilateral (PP < PSGE), IC BCa 95 % de la mediana y
      rank-biserial. Se informa también la diferencia mediana de entropía (PP - PSGE) por celda.
  X2 (B2) Correlación parcial. Spearman entre log APG+ATG y log brecha, y Spearman parcial controlando
      log NRMSE de test (correlación parcial de primer orden sobre rangos):
      a) dentro de cada condición, a través de las 40 celdas (la cifra 0,82-0,87 del artículo);
      b) dentro de cada celda, a través de las 11 condiciones (la cifra 0,27 del artículo).
  X3 (B9) H-A1 y H-C1 (Holm) y NR sin Keijzer-4 ni Keijzer-14 (NRMSE de SGEF ~1).
  X4 (B3) Trayectorias por generación del brazo S (remap_rate, entropy, kl_update): mediana y cuartiles
      sobre todas las ejecuciones de SGEF, PSGE y PSGE-PP con lambda 0,01 y 0,1; un CSV por métrica,
      con columnas listas para pgfplots.

Uso (desde sge/, en el servidor o donde estén los JSON):
  python -m examples.analyze_remap_exploratory --root ~/psge-results/remap_confirmation \
      --output ~/psge-results/meta/remap_exploratory_<fecha>/exploratory
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
from examples.analyze_remap_study import (EPS, Data, fmt_p, h_a1, h_c1, load, log_, nr_secondary,  # noqa: E402
                                          robust_mean, spearman_rho)
from examples.stats_utils import bca_ci, holm, rank_biserial, wilcoxon_exact  # noqa: E402

FIXED_PAIRS = [(0.05, 0.02), (0.1, 0.02), (0.1, 0.05)]           # (lambda PP, lambda PSGE)
EXCLUDE_X3 = ("keijzer4", "keijzer14")
TRAJ_CONDITIONS = ["sgef", "psge_lf0.01", "psge_lf0.1", "psge_pp_lf0.01", "psge_pp_lf0.1"]
TRAJ_METRICS = ["remap_rate", "entropy", "kl_update"]


def pp(l):
    return f"psge_pp_lf{l:g}"


def ps(l):
    return f"psge_lf{l:g}"


def _test(effects, label):
    e = np.asarray(effects, float)
    w, p, n = wilcoxon_exact(e, alternative="less")
    lo, hi, meth = bca_ci(e, stat=np.median, n_boot=10000)
    return {"label": label, "W_plus": w, "p_one_sided": p, "n_nonzero": n, "median_log_ratio": float(np.median(e)),
            "ratio": math.exp(float(np.median(e))), "ci95_ratio": [math.exp(lo), math.exp(hi)], "ci_method": meth,
            "rank_biserial": rank_biserial(e), "n_pp_lower": int(np.sum(e < 0)), "n": int(len(e))}


# ------------------------------------------------------------------------------------------ X1

def x1_entropy_matched(d):
    out = {"fixed_pairs": [], "per_cell_matching": None}
    for lpp, lps in FIXED_PAIRS:
        if lpp not in d.lambdas or lps not in d.lambdas:
            continue
        eff, dh = [], []
        for b in d.benchmarks:
            cells = [(b, r) for r in d.regimes if (b, r) in d.seeds]
            eff.append(robust_mean([d.cell_effect(c, pp(lpp), ps(lps)) for c in cells]))
        for c in d.cells:
            dh.append(d.cell_median(c, pp(lpp), "entropy") - d.cell_median(c, ps(lps), "entropy"))
        res = _test(eff, f"PP {lpp:g} vs PSGE {lps:g}")
        res.update({"median_entropy_diff_pp_minus_psge": float(np.median(dh)),
                    "per_benchmark": dict(zip(d.benchmarks, eff))})
        out["fixed_pairs"].append(res)
    # b) emparejamiento por celda
    eff, dh, chosen = [], [], defaultdict(int)
    for b in d.benchmarks:
        per = []
        for r in d.regimes:
            c = (b, r)
            if c not in d.seeds:
                continue
            for lpp in d.lambdas:
                hpp = d.cell_median(c, pp(lpp), "entropy")
                lps = min(d.lambdas, key=lambda l: abs(d.cell_median(c, ps(l), "entropy") - hpp))
                chosen[(lpp, lps)] += 1
                per.append(d.cell_effect(c, pp(lpp), ps(lps)))
                dh.append(hpp - d.cell_median(c, ps(lps), "entropy"))
        eff.append(robust_mean(per))
    res = _test(eff, "PP vs PSGE con entropía más próxima por celda")
    res.update({"median_abs_entropy_diff": float(np.median(np.abs(dh))),
                "median_entropy_diff_pp_minus_psge": float(np.median(dh)),
                "matches": {f"PP {a:g} -> PSGE {b:g}": n for (a, b), n in sorted(chosen.items())},
                "per_benchmark": dict(zip(d.benchmarks, eff))})
    out["per_cell_matching"] = res
    return out


# ------------------------------------------------------------------------------------------ X2

def partial_spearman(x, y, z):
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    if len(x) < 4:
        return float("nan")
    rxy, rxz, ryz = spearman_rho(x, y), spearman_rho(x, z), spearman_rho(y, z)
    den = math.sqrt(max(0.0, (1 - rxz ** 2) * (1 - ryz ** 2)))
    return float((rxy - rxz * ryz) / den) if den > 0 else float("nan")


def x2_partial(d):
    def vals(cell, c):
        return (d.cell_log_median(cell, c), d.cell_log_median(cell, c, "gap"), d.cell_log_median(cell, c, "nrmse"))

    across = {}
    for c in d.conditions:
        v = np.array([vals(cell, c) for cell in d.cells])
        across[c] = {"rho": spearman_rho(v[:, 0], v[:, 1]), "partial_rho_given_nrmse": partial_spearman(*v.T),
                     "rho_stab_nrmse": spearman_rho(v[:, 0], v[:, 2]), "rho_gap_nrmse": spearman_rho(v[:, 1], v[:, 2])}
    within = {"rho": [], "partial": []}
    for cell in d.cells:
        v = np.array([vals(cell, c) for c in d.conditions])
        within["rho"].append(spearman_rho(v[:, 0], v[:, 1]))
        within["partial"].append(partial_spearman(*v.T))
    w = {k: np.array(v, float) for k, v in within.items()}
    rng = lambda key: [float(np.nanmin([a[key] for a in across.values()])), float(np.nanmax([a[key] for a in across.values()]))]  # noqa: E731
    return {"across_cells_by_condition": across,
            "across_range_rho": rng("rho"), "across_range_partial": rng("partial_rho_given_nrmse"),
            "within_cell_mean_rho": float(np.nanmean(w["rho"])), "within_cell_sd_rho": float(np.nanstd(w["rho"], ddof=1)),
            "within_cell_mean_partial": float(np.nanmean(w["partial"])),
            "within_cell_sd_partial": float(np.nanstd(w["partial"], ddof=1))}


# ------------------------------------------------------------------------------------------ X3

def x3_exclusion(rows):
    kept = [r for r in rows if r["benchmark"] not in EXCLUDE_X3]
    d = Data(kept, EPS, "test")
    a1, c1 = h_a1(d), h_c1(d)
    pa = holm([a1["p"], c1["p"]])
    nr = nr_secondary(d)
    return {"excluded": list(EXCLUDE_X3), "benchmarks": d.benchmarks,
            "H-A1": {"p": a1["p"], "p_holm": pa[0], "ratio_lmax_vs_sgef": math.exp(a1["median_log_ratio_lmax_vs_sgef"]),
                     "ci95_ratio": [math.exp(x) for x in a1["ci95"]]},
            "H-C1": {"p": c1["p"], "p_holm": pa[1], "ratio": math.exp(c1["median_log_ratio"]),
                     "ci95_ratio": [math.exp(x) for x in c1["ci95"]], "n_pp_lower": c1["n_benchmarks_pp_lower"]},
            "NR": {"mean_rel_pct": nr["mean_rel_pct"], "ci90_rel_pct": [(math.exp(x) - 1) * 100 for x in nr["ci90"]],
                   "non_inferior": nr["non_inferior"]}}


# ------------------------------------------------------------------------------------------ X4

def x4_trajectories(rows, prefix):
    series = defaultdict(list)                     # (condición, métrica) -> lista de trayectorias
    for r in rows:
        if r["condition"] not in TRAJ_CONDITIONS:
            continue
        t = r.get("arm_S", {}).get("trajectory", {})
        for m in TRAJ_METRICS:
            if m in t:
                series[(r["condition"], m)].append(t[m])
    paths = {}
    for m in TRAJ_METRICS:
        cols, n_gen = {}, None
        for c in TRAJ_CONDITIONS:
            S = series.get((c, m))
            if not S:
                continue
            L = min(len(s) for s in S)
            A = np.array([s[:L] for s in S], float)
            n_gen = L if n_gen is None else min(n_gen, L)
            q = np.nanpercentile(A, [25, 50, 75], axis=0)
            tag = c.replace("psge_pp_lf", "pp").replace("psge_lf", "psge").replace(".", "")
            cols[f"{tag}_q25"], cols[f"{tag}_med"], cols[f"{tag}_q75"] = q
        if not cols:
            continue
        path = f"{prefix}_traj_{m}.csv"
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["gen"] + list(cols))
            for g in range(n_gen):
                wr.writerow([g] + [f"{cols[k][g]:.6g}" for k in cols])
        paths[m] = path
    return {"conditions": TRAJ_CONDITIONS, "n_runs": {f"{c}/{m}": len(v) for (c, m), v in series.items()},
            "csv": paths}


# ------------------------------------------------------------------------------------------ informe

def report(res):
    out = []
    w = out.append
    w("ANÁLISIS EXPLORATORIO (no prerregistrado): revisión del artículo GECCO")
    w(f"{res['n_runs']} ejecuciones emparejadas; EPS = {EPS:g}")
    w("")
    w("== X1 (B1) PSGE-PP frente a PSGE con entropía final parecida")
    for t in res["X1"]["fixed_pairs"] + [res["X1"]["per_cell_matching"]]:
        w(f"{t['label']}: ratio mediano x{t['ratio']:.2f} [IC95 {t['ci95_ratio'][0]:.2f}, {t['ci95_ratio'][1]:.2f}], "
          f"PP menor en {t['n_pp_lower']}/{t['n']}, Wilcoxon unilateral W+ = {t['W_plus']:.1f}, p = {fmt_p(t['p_one_sided'])}, "
          f"rank-biserial {t['rank_biserial']:+.2f}, dif. entropía PP-PSGE {t['median_entropy_diff_pp_minus_psge']:+.3f}")
    w("    emparejamientos por celda: " + ", ".join(f"{k}: {v}" for k, v in res["X1"]["per_cell_matching"]["matches"].items()))
    w("")
    x = res["X2"]
    w("== X2 (B2) APG+ATG frente a la brecha, con y sin controlar la NRMSE de test")
    w(f"A través de celdas, por condición: rho {x['across_range_rho'][0]:.2f}-{x['across_range_rho'][1]:.2f}; "
      f"parcial | NRMSE {x['across_range_partial'][0]:.2f}-{x['across_range_partial'][1]:.2f}")
    for c, v in x["across_cells_by_condition"].items():
        w(f"    {c:<16s} rho {v['rho']:+.2f}  parcial {v['partial_rho_given_nrmse']:+.2f}  "
          f"rho(estab,NRMSE) {v['rho_stab_nrmse']:+.2f}  rho(brecha,NRMSE) {v['rho_gap_nrmse']:+.2f}")
    w(f"Dentro de cada celda (11 condiciones): rho media {x['within_cell_mean_rho']:.2f} (DE {x['within_cell_sd_rho']:.2f}); "
      f"parcial media {x['within_cell_mean_partial']:.2f} (DE {x['within_cell_sd_partial']:.2f})")
    w("")
    x = res["X3"]
    w(f"== X3 (B9) Sin {', '.join(x['excluded'])} (n = {len(x['benchmarks'])})")
    w(f"H-A1: x{x['H-A1']['ratio_lmax_vs_sgef']:.2f} [IC95 {x['H-A1']['ci95_ratio'][0]:.2f}, {x['H-A1']['ci95_ratio'][1]:.2f}], "
      f"p Holm {fmt_p(x['H-A1']['p_holm'])}")
    w(f"H-C1: x{x['H-C1']['ratio']:.2f} [IC95 {x['H-C1']['ci95_ratio'][0]:.2f}, {x['H-C1']['ci95_ratio'][1]:.2f}], "
      f"p Holm {fmt_p(x['H-C1']['p_holm'])}, PP menor en {x['H-C1']['n_pp_lower']}/{len(x['benchmarks'])}")
    w(f"NR: {x['NR']['mean_rel_pct']:+.1f} % [IC90 {x['NR']['ci90_rel_pct'][0]:+.1f}, {x['NR']['ci90_rel_pct'][1]:+.1f}] -> "
      f"{'no inferior' if x['NR']['non_inferior'] else 'no se demuestra no inferioridad'}")
    w("")
    w("== X4 (B3) Trayectorias: " + ", ".join(res["X4"]["csv"].values()))
    return "\n".join(out)


def analyze(rows, prefix=None):
    d = Data(rows, EPS, "test")
    res = {"n_runs": len(rows), "X1": x1_entropy_matched(d), "X2": x2_partial(d), "X3": x3_exclusion(rows)}
    res["X4"] = x4_trajectories(rows, prefix) if prefix else {"csv": {}}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True, help="prefijo: <prefijo>.json, <prefijo>.txt, <prefijo>_traj_*.csv")
    a = p.parse_args()
    rows = load(a.root)
    if not rows:
        raise SystemExit(f"no hay resultados en {a.root}")
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    res = analyze(rows, a.output)
    txt = report(res)
    with open(a.output + ".json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    with open(a.output + ".txt", "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
