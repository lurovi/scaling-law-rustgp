#!/usr/bin/env python3
"""
predict_config_real.py
======================

Predictive/prescriptive half of the GP scaling-law meta-learner, run on the
real tables:
    anova_importance_vectors.csv      (importance: 7 fANOVA shares per instance)
    aggregated_performance_data.csv   (grid: 64 cells per instance, log10_TestRMSE)

Instance = (regression_dataset, meta_dataset).  21 instances = 7 systems x 3 sets.

Method (leave-one-SYSTEM-out; predict a *new algorithm*):
    1. hold out one system (all 3 of its datasets)
    2. MATCH   : nearest training instance in IMPORTANCE space (7-vector)
    3. BUDGET  : keep configs with cost = Train*Pop*Gen <= threshold  (SWEPT)
    4. PRESCRIBE: neighbour's best affordable cell -> (Train,Pop,Gen)
    5. SCORE   : that cell's error on the held-out instance's own grid,
                 regret = error - held-out oracle (best affordable there)

Baseline (no matching): most common best affordable cell across training
instances, applied to the held-out instance. Matching must beat this.

Step 3 is swept over several budget thresholds so you can see how regret behaves
as the affordable budget grows.
"""

import argparse
import numpy as np, pandas as pd

KEYS = ["regression_dataset", "meta_dataset"]
HP = ["TrainSize", "PopulationSize", "Generations"]
IMP = ["TrainSize", "PopulationSize", "Generations",
       "TrainSize:PopulationSize", "TrainSize:Generations",
       "PopulationSize:Generations", "TrainSize:PopulationSize:Generations"]


def load(imp_path, grid_path):
    imp = pd.read_csv(imp_path)
    grid = pd.read_csv(grid_path)
    grid["cost"] = grid["TrainSize"] * grid["PopulationSize"] * grid["Generations"]
    return imp, grid


def best_affordable(sub, cap):
    """(config tuple, error) of the min-error cell with cost <= cap; None if none."""
    aff = sub[sub["cost"] <= cap]
    if aff.empty:
        return None
    r = aff.loc[aff["log10_TestRMSE"].idxmin()]
    return (int(r.TrainSize), int(r.PopulationSize), int(r.Generations)), float(r.log10_TestRMSE)


def error_of(sub, cfg):
    """error of a specific config on one instance's grid (config always exists)."""
    m = sub[(sub.TrainSize == cfg[0]) & (sub.PopulationSize == cfg[1]) &
            (sub.Generations == cfg[2])]
    return float(m["log10_TestRMSE"].iloc[0]) if len(m) else np.nan


def run(imp, grid, thresholds):
    systems = sorted(imp["meta_dataset"].unique())
    gidx = {k: g for k, g in grid.groupby(KEYS)}          # instance -> grid rows
    rows = []

    for cap in thresholds:
        for held in systems:                              # leave one system out
            train = imp[imp.meta_dataset != held]
            Xtr = train[IMP].to_numpy(float)

            # no-matching baseline: most common best affordable cell in training
            tr_best = [best_affordable(gidx[tuple(r[KEYS])], cap)
                       for _, r in train.iterrows()]
            tr_best = [b[0] for b in tr_best if b]
            base_cfg = max(set(tr_best), key=tr_best.count)

            for _, row in imp[imp.meta_dataset == held].iterrows():
                key = (row.regression_dataset, row.meta_dataset)
                x = row[IMP].to_numpy(float)
                nb = train.iloc[np.linalg.norm(Xtr - x, axis=1).argmin()]
                nb_key = (nb.regression_dataset, nb.meta_dataset)

                held_grid = gidx[key]
                oracle_cfg, oracle_err = best_affordable(held_grid, cap)
                match_cfg = best_affordable(gidx[nb_key], cap)[0]

                match_err = error_of(held_grid, match_cfg)
                base_err = error_of(held_grid, base_cfg)
                rows.append(dict(
                    threshold=cap, system=held, dataset=row.regression_dataset,
                    neighbour=f"{nb.meta_dataset}/{nb.regression_dataset}",
                    match_cfg=match_cfg, oracle_cfg=oracle_cfg,
                    match_regret=match_err - oracle_err,
                    base_regret=base_err - oracle_err))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--importance", default="/mnt/user-data/uploads/anova_importance_vectors.csv")
    ap.add_argument("--grid", default="/mnt/user-data/uploads/aggregated_performance_data.csv")
    ap.add_argument("--out", default="/mnt/user-data/outputs/prediction_regret_real.csv")
    a = ap.parse_args()

    imp, grid = load(a.importance, a.grid)
    costs = np.sort(grid["cost"].unique())

    # step-3 sweep: 8 budget caps spanning cheapest..full grid
    thresholds = [int(costs[i]) for i in
                  np.linspace(0, len(costs) - 1, 8).round().astype(int)]
    print(f"instances: {imp.shape[0]} | grid cells/instance: "
          f"{len(grid)//imp.shape[0]} | cost range: {costs.min():,}..{costs.max():,}")
    print(f"budget thresholds (caps) swept: {thresholds}\n")

    res = run(imp, grid, thresholds)

    print("=== step-3 threshold sweep (mean regret vs oracle, log10 RMSE; lower better) ===")
    tab = res.groupby("threshold").agg(
        n_affordable_note=("threshold", "size"),
        match_regret=("match_regret", "mean"),
        base_regret=("base_regret", "mean")).round(4)
    tab["match_beats_base_by"] = (tab["base_regret"] - tab["match_regret"]).round(4)
    print(tab[["match_regret", "base_regret", "match_beats_base_by"]].to_string())

    print("\n=== per system (mean over datasets & thresholds) ===")
    per = res.groupby("system")[["match_regret", "base_regret"]].mean().round(4)
    print(per.to_string())

    print(f"\noverall  match regret : {res.match_regret.mean():.4f}"
          f"   baseline regret : {res.base_regret.mean():.4f}")
    res.to_csv(a.out, index=False)
    print(f"detail written: {a.out}")


if __name__ == "__main__":
    main()
