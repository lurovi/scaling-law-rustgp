#!/usr/bin/env python3
"""Cosine-distance versions of both protocols (LOSO and LOIO), same method
otherwise. Prints sweep + per-system tables and overall means for each."""
import itertools
import numpy as np, pandas as pd

KEYS = ["regression_dataset", "meta_dataset"]
IMP = ["TrainSize", "PopulationSize", "Generations",
       "TrainSize:PopulationSize", "TrainSize:Generations",
       "PopulationSize:Generations", "TrainSize:PopulationSize:Generations"]

imp = pd.read_csv("anova_importance_vectors.csv")
grid = pd.read_csv("aggregated_performance_data.csv")
grid["cost"] = grid.TrainSize * grid.PopulationSize * grid.Generations
gidx = {k: g for k, g in grid.groupby(KEYS)}
costs = np.sort(grid["cost"].unique())
THR = [int(costs[i]) for i in np.linspace(0, len(costs)-1, 8).round().astype(int)]

def best_aff(sub, cap):
    aff = sub[sub.cost <= cap]
    if aff.empty: 
        return None
    r = aff.loc[aff.log10_TestRMSE.idxmin()]
    return (int(r.TrainSize), int(r.PopulationSize), int(r.Generations)), float(r.log10_TestRMSE)

def err_of(sub, cfg):
    m = sub[(sub.TrainSize==cfg[0]) & (sub.PopulationSize==cfg[1]) & (sub.Generations==cfg[2])]
    return float(m.log10_TestRMSE.iloc[0]) if len(m) else np.nan

def cos_dist(X, x):
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    xn = x / (np.linalg.norm(x) + 1e-12)
    return 1.0 - Xn @ xn

def run(protocol):
    rows = []
    for cap in THR:
        if protocol == "loso":
            splits = [(imp[imp.meta_dataset==s], imp[imp.meta_dataset!=s])
                      for s in sorted(imp.meta_dataset.unique())]
        else:  # loio
            splits = [(imp.iloc[[i]], imp.drop(imp.index[i])) for i in range(len(imp))]
        for heldset, train in splits:
            Xtr = train[IMP].to_numpy(float)
            tb = [best_aff(gidx[tuple(r[KEYS])], cap) for _, r in train.iterrows()]
            tb = [b[0] for b in tb if b]
            base_cfg = max(set(tb), key=tb.count)
            for _, held in heldset.iterrows():
                key = (held.regression_dataset, held.meta_dataset)
                nb = train.iloc[cos_dist(Xtr, held[IMP].to_numpy(float)).argmin()]
                nb_key = (nb.regression_dataset, nb.meta_dataset)
                hg = gidx[key]
                ocfg, oerr = best_aff(hg, cap)
                mcfg = best_aff(gidx[nb_key], cap)[0]
                rows.append(dict(threshold=cap, system=held.meta_dataset,
                                 match_regret=err_of(hg, mcfg)-oerr,
                                 base_regret=err_of(hg, base_cfg)-oerr))
    return pd.DataFrame(rows)

ncfg = {t: sum(c <= t for c in sorted(x*y*z for x,y,z in itertools.product([50,100,200,500],repeat=3))) for t in THR}

for proto, name in [("loso","LEAVE-ONE-SYSTEM-OUT"), ("loio","LEAVE-ONE-INSTANCE-OUT")]:
    r = run(proto)
    r.to_csv(f"prediction_regret_{proto}_cosine.csv", index=False)
    print(f"\n########## {name}  (COSINE) ##########")
    sw = r.groupby("threshold")[["match_regret","base_regret"]].mean()
    sw["adv"] = sw.base_regret - sw.match_regret
    sw["ncfg"] = [ncfg[t] for t in sw.index]
    print(sw[["ncfg","match_regret","base_regret","adv"]].round(4).to_string())
    print("-- per system --")
    print(r.groupby("system")[["match_regret","base_regret"]].mean().round(4).to_string())
    print(f"OVERALL match {r.match_regret.mean():.4f}  base {r.base_regret.mean():.4f}")
