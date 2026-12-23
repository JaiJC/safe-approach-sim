"""Reproduces every number and figure in the README. `python -m approachsim.experiments` (~5 min on 2 cores)."""
from __future__ import annotations
import json, sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from .sim import Cfg, run, wilson

OUT = "results"
EST = ["dead", "kalman", "bayes"]
LABEL = {"dead": "dead-reckoning (odometry only)", "kalman": "Kalman, hard data association",
         "bayes": "Bayes grid filter, association-aware"}
KS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
KS_REQ = KS + [3.5, 4.0]                                    # heatmap needs a wider margin grid at low map error
SEED = 11


def summarize(r):
    n = len(r["violation"]); fin = r["done"] & ~r["aborted"]
    lo, hi = wilson(int(r["violation"].sum()), n)
    return dict(viol=float(r["violation"].mean()), viol_lo=lo, viol_hi=hi, viol_loc=float(r["violation_loc"].mean()),
                handoffs=float(r["handoffs"].mean()), auto=float(r["auto_frac"].mean()),
                aborted=float(r["aborted"].mean()), gap=float(r["gap"][fin].mean()) if fin.any() else float("nan"), n=n)


def job(a):
    kind, est, cfg, alpha, n = a
    r = run(cfg, est, alpha, n, SEED)
    return (kind, est, cfg, alpha), summarize(r)


def main(n_fast=6000, n_bayes=2500):
    base = Cfg(); jobs = []
    for est in EST:                                           # E1 frontier
        for k in KS:
            jobs.append(("frontier", est, replace(base, k_margin=k), 0.05, n_bayes if est == "bayes" else n_fast))
    slip = replace(base, kappa_sd=0.10)                       # E3 unmodelled persistent slip
    for est in EST:
        for k in KS:
            jobs.append(("slip", est, replace(slip, k_margin=k), 0.05, n_bayes if est == "bayes" else n_fast))
    for a in [0.002, 0.01, 0.03, 0.1, 0.3]:                   # E4: handoff policy at an aggressive plan
        for est in EST:
            jobs.append(("alpha", est, replace(base, k_margin=1.0), a, n_bayes if est == "bayes" else n_fast))
    for rec in [0.2, 0.4, 0.6, 0.8]:                          # E2 perception x map requirements (Bayes)
        for sm in [1.0, 2.0, 3.0, 4.0]:
            for k in KS_REQ:
                jobs.append(("req", "bayes", replace(base, recall=rec, sigma_map=sm, k_margin=k), 0.05, 1500))
    t0 = time.time(); res = []
    with Pool(2) as p:
        for i, o in enumerate(p.imap_unordered(job, jobs, chunksize=1)):
            res.append(o)
            if i % 20 == 0: print(f"{i}/{len(jobs)} {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
    pit = {}
    for est in EST:                                           # E5 calibration (no policy: alpha=1)
        pit[est] = run(base, est, 1.0, 3000, SEED, shadow_pit_step=70)["pit"].tolist()
    pit0 = {}                                                 # E6: same, with the map error removed (tests the cause of overconfidence)
    nomap = replace(base, sigma_map=1e-6)
    for est in ("kalman", "bayes"):
        pit0[est] = run(nomap, est, 1.0, 3000, SEED, shadow_pit_step=70)["pit"].tolist()
    import os; os.makedirs(OUT, exist_ok=True)
    json.dump(dict(res=[dict(kind=k[0], est=k[1], k_margin=k[2].k_margin, alpha=k[3], recall=k[2].recall,
                              sigma_map=k[2].sigma_map, kappa_sd=k[2].kappa_sd, **v) for k, v in res], pit=pit, pit0=pit0),
              open(f"{OUT}/raw.json", "w"))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
