#!/usr/bin/env python3
"""
predict_config_loio.py
======================

Leave-one-INSTANCE-out variant of the prescriptive meta-model (appendix).

Identical method to predict_config_real.py, except the held-out unit is a single
(regression_dataset, meta_dataset) instance rather than an entire system:
    - hold out one of the 21 instances
    - MATCH   : nearest of the remaining 20 instances in IMPORTANCE space (7-vec)
    - BUDGET  : keep configs with cost = Train*Pop*Gen <= threshold  (SWEPT)
    - PRESCRIBE: neighbour's best affordable cell -> (Train,Pop,Gen)
    - SCORE   : that cell's error on the held-out grid; regret vs its oracle
Baseline: most common best affordable cell across the 20 training instances.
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
    aff = sub[sub["cost"] <= cap]
    if aff.empty:
        return None
    r = aff.loc[aff["log10_TestRMSE"].idxmin()]
    return (int(r.TrainSize), int(r.PopulationSize), int(r.Generations)), float(r.log10_TestRMSE)


def error_of(sub, cfg):
    m = sub[(sub.TrainSize == cfg[0]) & (sub.PopulationSize == cfg[1]) &
            (sub.Generations == cfg[2])]
    return float(m["log10_TestRMSE"].iloc[0]) if len(m) else np.nan


def run(imp, grid, thresholds):
    gidx = {k: g for k, g in grid.groupby(KEYS)}
    rows = []
    for cap in thresholds:
        for i in range(len(imp)):                          # leave one instance out
            held = imp.iloc[i]
            train = imp.drop(imp.index[i])
            Xtr = train[IMP].to_numpy(float)

            tr_best = [best_affordable(gidx[tuple(r[KEYS])], cap)
                       for _, r in train.iterrows()]
            tr_best = [b[0] for b in tr_best if b]
            base_cfg = max(set(tr_best), key=tr_best.count)

            key = (held.regression_dataset, held.meta_dataset)
            x = held[IMP].to_numpy(float)
            nb = train.iloc[np.linalg.norm(Xtr - x, axis=1).argmin()]
            nb_key = (nb.regression_dataset, nb.meta_dataset)

            held_grid = gidx[key]
            oracle_cfg, oracle_err = best_affordable(held_grid, cap)
            match_cfg = best_affordable(gidx[nb_key], cap)[0]

            rows.append(dict(
                threshold=cap, system=held.meta_dataset,
                dataset=held.regression_dataset,
                neighbour=f"{nb.meta_dataset}/{nb.regression_dataset}",
                match_cfg=match_cfg, oracle_cfg=oracle_cfg,
                match_regret=error_of(held_grid, match_cfg) - oracle_err,
                base_regret=error_of(held_grid, base_cfg) - oracle_err))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--importance", default="/mnt/user-data/uploads/anova_importance_vectors.csv")
    ap.add_argument("--grid", default="/mnt/user-data/uploads/aggregated_performance_data.csv")
    ap.add_argument("--out", default="/mnt/user-data/outputs/prediction_regret_loio.csv")
    a = ap.parse_args()

    imp, grid = load(a.importance, a.grid)
    costs = np.sort(grid["cost"].unique())
    thresholds = [int(costs[i]) for i in
                  np.linspace(0, len(costs) - 1, 8).round().astype(int)]
    print(f"instances: {imp.shape[0]} | leave-one-INSTANCE-out")
    print(f"budget thresholds swept: {thresholds}\n")

    res = run(imp, grid, thresholds)

    print("=== step-3 threshold sweep (mean regret vs oracle; lower better) ===")
    tab = res.groupby("threshold")[["match_regret", "base_regret"]].mean()
    tab["adv"] = tab["base_regret"] - tab["match_regret"]
    print(tab.round(4).to_string())

    print("\n=== per system (mean over datasets & thresholds) ===")
    print(res.groupby("system")[["match_regret", "base_regret"]].mean().round(4).to_string())

    print(f"\noverall  match: {res.match_regret.mean():.4f}   base: {res.base_regret.mean():.4f}")
    res.to_csv(a.out, index=False)
    print(f"detail: {a.out}")

    # affordable counts for the table
    import itertools
    lv = [50, 100, 200, 500]
    allcost = sorted(x*y*z for x, y, z in itertools.product(lv, repeat=3))
    print("\naffordable #cfg per threshold:",
          {t: sum(c <= t for c in allcost) for t in thresholds})


if __name__ == "__main__":
    main()
