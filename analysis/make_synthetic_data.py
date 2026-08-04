import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

datasets = ["1595_poker", "1191_BNG_pbc", "1196_BNG_pharynx"]
fset = "sum,sub,mul,div"
other_fsets = ["sum,sub,mul,div,pow"]  # to prove the Fset filter works

def gen_meta(train_sizes, pop_sizes, gens_list, seeds, scale_by_dataset, noise=0.05):
    rows = []
    for ds in datasets:
        base_scale = scale_by_dataset[ds]
        for t in train_sizes:
            for p in pop_sizes:
                for g in gens_list:
                    # a synthetic "true" scaling law with interactions, in log space
                    log_rmse_true = (
                        2.0
                        - 0.35 * np.log10(t)
                        + 0.10 * np.log10(p)
                        - 0.05 * np.log10(g)
                        + 0.02 * np.log10(p) * np.log10(g) / 5.0
                        - 0.01 * np.log10(t) * np.log10(p) / 5.0
                    )
                    for s in seeds:
                        noisy = log_rmse_true + rng.normal(0, noise)
                        test_rmse = base_scale * 10 ** noisy
                        train_rmse = test_rmse * rng.uniform(0.5, 0.9)
                        rows.append({
                            "SeedIndex": s, "Dataset": ds, "Fset": fset,
                            "TrainSize": t, "PopulationSize": p, "Generations": g,
                            "TrainRMSE": train_rmse, "TestRMSE": test_rmse,
                        })
                        # also add a few rows with a different Fset to test filtering
                        rows.append({
                            "SeedIndex": s, "Dataset": ds, "Fset": other_fsets[0],
                            "TrainSize": t, "PopulationSize": p, "Generations": g,
                            "TrainRMSE": train_rmse * 1.1, "TestRMSE": test_rmse * 1.1,
                        })
    return pd.DataFrame(rows)

scale_by_dataset = {"1595_poker": 0.8, "1191_BNG_pbc": 1200.0, "1196_BNG_pharynx": 300.0}

# Main train meta-dataset: seeds 1-20, sizes include values >1000 too (filtered later by --max-not-large)
main_df = gen_meta(
    train_sizes=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    pop_sizes=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    gens_list=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    seeds=list(range(1, 21)),
    scale_by_dataset=scale_by_dataset,
)
main_df.to_csv("synthetic_main_meta.csv", index=False)

# Validation meta-dataset: seeds 21-30, same full grid (includes large values)
val_df = gen_meta(
    train_sizes=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    pop_sizes=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    gens_list=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    seeds=list(range(21, 31)),
    scale_by_dataset=scale_by_dataset,
)
val_df.to_csv("synthetic_validation_meta.csv", index=False)

# "Other GP method" meta-dataset: smaller grid, 10 reps, slightly different underlying law
def gen_other(seed_offset, noise=0.08, effect_scale=1.3):
    rows = []
    for ds in datasets:
        base_scale = scale_by_dataset[ds]
        for t in [50, 100, 200, 500]:
            for p in [50, 100, 200, 500]:
                for g in [50, 100, 200, 500]:
                    log_rmse_true = (
                        2.0
                        - 0.35 * effect_scale * np.log10(t)
                        + 0.10 * effect_scale * np.log10(p)
                        - 0.05 * effect_scale * np.log10(g)
                    )
                    for s in range(1, 11):
                        noisy = log_rmse_true + np.random.default_rng(seed_offset + s).normal(0, noise)
                        test_rmse = base_scale * 10 ** noisy
                        train_rmse = test_rmse * 0.7
                        rows.append({
                            "SeedIndex": s, "Dataset": ds, "Fset": fset,
                            "TrainSize": t, "PopulationSize": p, "Generations": g,
                            "TrainRMSE": train_rmse, "TestRMSE": test_rmse,
                        })
    return pd.DataFrame(rows)

gplearn_df = gen_other(seed_offset=100)
gplearn_df.to_csv("synthetic_gplearn_meta.csv", index=False)

deap_df = gen_other(seed_offset=200, effect_scale=0.9)
deap_df.to_csv("synthetic_deap_meta.csv", index=False)

print("Synthetic files written:", 
      ["synthetic_main_meta.csv", "synthetic_validation_meta.csv",
       "synthetic_gplearn_meta.csv", "synthetic_deap_meta.csv"])
