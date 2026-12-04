"""
fANOVA + Shapley hyperparameter-importance pipeline for the RustGP scaling-law study.

Expected input schema (one CSV per meta-dataset), matching the project draft:
    SeedIndex,Dataset,Fset,TrainSize,PopulationSize,Generations,TrainRMSE,TestRMSE

Because every meta-dataset in this project is a (near-)complete factorial grid over
{TrainSize, PopulationSize, Generations} (that was the experimental design choice),
we do NOT fit a black-box surrogate + approximate SHAP the way HyperSHAP/fANOVA do for
irregular HPO traces. Instead we:

  1. Aggregate repetitions (median TestRMSE per config, per dataset) -- as already done
     in the draft's heatmaps.
  2. Fit a full-factorial categorical ANOVA (statsmodels, Type II sums of squares) on
     log10(TestRMSE) ~ C(TrainSize) * C(PopulationSize) * C(Generations).
     This gives an *exact* variance decomposition into main effects, all pairwise
     interactions, the triple interaction, and residual -- the classical fANOVA
     quantity, computed in closed form instead of via a random-forest surrogate.
  3. Treat the ANOVA sum-of-squares terms as a cooperative "variance game" over the
     3 hyperparameters and compute exact Shapley values (n=3, so this is exact --
     no KernelSHAP/TreeSHAP approximation needed) apportioning total explained
     variance uniquely to TrainSize / PopulationSize / Generations.
  4. Optionally also fit a black-box surrogate (RandomForest/GBR) + TreeSHAP for
     dependence-plot-style visual diagnostics (direction of effects), as a
     complementary, non-exact companion to the exact grid-based analysis above.
  5. Compare importance rankings (Spearman) across multiple meta-datasets (main
     train grid, main grid with larger hyperparams, other GP
     implementations/variants) WITHOUT requiring any model to extrapolate --
     each meta-dataset gets its own independent decomposition, and we only compare
     the resulting importance/ranking structure.

Usage
-----
python fanova_shapley_pipeline.py \
    --main data/main_meta.csv \
    --validation data/validation_meta.csv \
    --other data/gplearn_meta.csv=gplearn data/deap_meta.csv=deap ... \
    --outdir results/ \
    --fset "sum,sub,mul,div" \
    --max-not-large 1000
"""

from __future__ import annotations

import argparse
import itertools
import math
import statistics
from pathlib import Path
from typing import Dict, Iterable, Optional
from typing import Any, List, Tuple
import matplotlib.colorbar as colorbar
import matplotlib.colors as mcolors
import matplotlib.ticker
from collections.abc import Callable
import seaborn as sns

import numpy as np
import pandas as pd
from stat_test import is_mannwhitneyu_passed, is_kruskalwallis_passed, perform_mannwhitneyu_holm_bonferroni
from scipy.stats import spearmanr, rankdata
from sympy import Symbol
import sympy


from sklearn.base import BaseEstimator, RegressorMixin

from matplotlib import pyplot as plt
preamble = r'''
            \usepackage{amsmath}
            \usepackage{libertine}
            \usepackage{xspace}

            \newcommand{\moranI}{$I$\xspace}
            \newcommand{\fsetId}[1]{\ensuremath{F_{#1}}\xspace}
            \newcommand{\pokerDataset}{\textsc{PKR}\xspace}
            \newcommand{\pbcDataset}{\textsc{PBC}\xspace}
            \newcommand{\pharynxDataset}{\textsc{PHY}\xspace}
            \newcommand{\planesDataset}{\textsc{PLN}\xspace}
            \newcommand{\mvDataset}{\textsc{MV}\xspace}
            \newcommand{\friedDataset}{\textsc{FRD}\xspace}
            \newcommand{\lowbwtDataset}{\textsc{LBW}\xspace}
            \newcommand{\housesDataset}{\textsc{HOU}\xspace}
            \newcommand{\echoMonthsDataset}{\textsc{ECM}\xspace}
            \newcommand{\spearmanFootrule}{\texttt{SF}\xspace}
            \newcommand{\logTenRMSE}{\ensuremath{\log_{10}(\text{RMSE})}\xspace}

            '''
plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.serif": "Computer Modern Roman",
    "text.latex.preamble": preamble,  'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False,
})

RANDOM_SEEDS = [83811, 14593, 3279, 97197, 36049, 32099, 29257, 18290, 96531, 13435,
                88697, 97081, 71483, 11396, 77398, 55303, 4166, 3906, 12281, 28658,
                30496, 66238, 78908, 3479, 73564, 26063, 93851, 85182, 91925, 71427,
                54988, 28894, 58879, 77237, 36464, 852, 99459, 20927, 91507, 55393,
                44598, 36422, 20380, 28222, 44119, 13397, 12157, 49798, 12677, 47053]

HP_COLS = ["TrainSize", "PopulationSize", "Generations"]

HP_COLS_ALIASES = {
    "TrainSize": "Size",
    "PopulationSize": "Population",
    "Generations": "Generations"
}

DPI = 800
EXT = '.pdf'

DATASET_ALIASES = {
    "1595_poker": r'\pokerDataset',
    "1191_BNG_pbc": r'\pbcDataset',
    "1196_BNG_pharynx": r'\pharynxDataset',
    "215_2dplanes": r'\planesDataset',
    "344_mv": r'\mvDataset',
    "564_fried": r'\friedDataset',
    "1193_BNG_lowbwt": r'\lowbwtDataset',
    "537_houses": r'\housesDataset',
    "1199_BNG_echoMonths": r'\echoMonthsDataset'
}

MAIN_DATASETS = ["1595_poker", "1191_BNG_pbc", "1196_BNG_pharynx"]
EXTRA_DATASETS = ["215_2dplanes", "344_mv", "564_fried", "1193_BNG_lowbwt", "537_houses", "1199_BNG_echoMonths"]

# --------------------------------------------------------------------------- #
# 1. Loading & aggregation
# --------------------------------------------------------------------------- #

def load_other_gp_csv(csv_path: str) -> pd.DataFrame:
    """Load a CSV file in the other-GP-method format and return a DataFrame in the
    standard meta-dataset schema expected by load_and_aggregate().

    Input columns (example: DEAP, gplearn, …):
        algorithm, dataset, seed_index, seed, fset, train_size, pop_size,
        num_gens, train_r2, train_mse, train_mae, test_r2, test_mse, test_mae

    Output columns (standard schema):
        SeedIndex, Dataset, Fset, TrainSize, PopulationSize, Generations,
        TrainRMSE, TestRMSE

    Transformations applied:
    - fset  : comma-separated (e.g. ``"sum,sub,mul,div"``) → underscore-joined
              (e.g. ``sum_sub_mul_div``) to match the RustGP meta-dataset convention.
    - RMSE  : computed as sqrt(MSE) from the ``train_mse`` / ``test_mse`` columns;
              negative MSE entries (numerical artefacts) are clipped to 0 before
              taking the square root.
    """
    df = pd.read_csv(csv_path)
    required = {"seed_index", "dataset", "fset", "train_size", "pop_size",
                "num_gens", "train_mse", "test_mse"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing expected columns: {missing}")

    return pd.DataFrame({
        "SeedIndex": df["seed_index"].values,
        "Dataset": df["dataset"].values,
        "Fset": df["fset"].str.replace(",", "_", regex=False),
        "TrainSize": df["train_size"].values,
        "PopulationSize": df["pop_size"].values,
        "Generations": df["num_gens"].values,
        "TrainRMSE": np.sqrt(df["train_mse"].clip(lower=0).values),
        "TestRMSE": np.sqrt(df["test_mse"].clip(lower=0).values),
    })


def aggregate_data_repetitions(df: pd.DataFrame, log10_transform: bool = True) -> pd.DataFrame:
    """Collapse repetitions to a single median TestRMSE per (Dataset, TrainSize, PopulationSize, Generations) cell."""
    agg = (
        df.groupby(["Dataset", "TrainSize", "PopulationSize", "Generations"])["TestRMSE"]
        .median()
        .reset_index()
    )
    if log10_transform:
        agg["log10_TestRMSE"] = np.log10(agg["TestRMSE"].clip(lower=1e-12))
    return agg


def load_and_aggregate(
    csv_path: str | pd.DataFrame,
    fset: str = "sum_sub_mul_div",
    seed_min: Optional[int] = None,
    seed_max: Optional[int] = None,
    max_not_large: Optional[int] = None,
    cap_percentile: float = 25.0,
    aggregate_repetitions: bool = True,
    log10_transform: bool = True,
    only_strict_subset_of_hp: Optional[set[int]] = None,
) -> pd.DataFrame:
    """Load a meta-dataset CSV (or an already-loaded DataFrame), filter, cap
    infinities per dataset, and aggregate repetitions to a median TestRMSE per
    (Dataset, TrainSize, PopulationSize, Generations).

    Parameters
    ----------
    csv_path : path to a CSV in the standard schema, or a DataFrame already in
        that schema (e.g. the output of load_other_gp_csv()).
    fset : Fset value to keep.  The standard RustGP meta-dataset uses underscore-
        joined names (e.g. ``sum_sub_mul_div``); pass the same string used in the
        Fset column of the file being loaded.
    seed_min, seed_max : inclusive SeedIndex filter (e.g. 1..20 for the "seen" train
        partition, 21..30 for the held-out-seed validation partition).
    max_not_large : if given, keep only configs where TrainSize, PopulationSize and
        Generations are all <= this value ("not large", matches the draft's
        seed_index < 21 + <=1000 filter used for the function-set analysis).
    cap_percentile : percentile (of non-infinite values, per Dataset) used to replace
        +inf entries, following the draft's capping convention (max + p-th percentile).
    aggregate_repetitions : if True, collapse repetitions to a single median TestRMSE per (Dataset, TrainSize, PopulationSize, Generations) cell.  If False, keep all repetitions (useful for plotting boxplots of the raw distribution).
    log10_transform : if True, apply a log10 transformation to the TestRMSE values.
    only_strict_subset_of_hp : if given, keep only the specified hyperparameters. Specifically, this is a set of values (e.g., 50, 100, 200, 500), so that we want only the configurations whose HP values of PopulationSize, TrainSize, and Generations are all in this set, we do not include configurations where any of these values is outside the set.
    """
    if isinstance(csv_path, pd.DataFrame):
        df = csv_path.copy()
        _src = "<DataFrame>"
    else:
        df = pd.read_csv(csv_path)
        _src = str(csv_path)

    required = {"SeedIndex", "Dataset", "Fset", "TrainSize", "PopulationSize",
                "Generations", "TrainRMSE", "TestRMSE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{_src} is missing expected columns: {missing}")

    df = df[df["Fset"] == fset].copy()

    if seed_min is not None:
        df = df[df["SeedIndex"] >= seed_min]
    if seed_max is not None:
        df = df[df["SeedIndex"] <= seed_max]
    if max_not_large is not None:
        mask = (
            (df["TrainSize"] <= max_not_large)
            & (df["PopulationSize"] <= max_not_large)
            & (df["Generations"] <= max_not_large)
        )
        df = df[mask]

    if only_strict_subset_of_hp is not None:
        df = df[
            df["TrainSize"].isin(only_strict_subset_of_hp)
            & df["PopulationSize"].isin(only_strict_subset_of_hp)
            & df["Generations"].isin(only_strict_subset_of_hp)
        ]

    if df.empty:
        raise ValueError(f"No rows left after filtering {_src} "
                          f"(fset={fset}, seeds=[{seed_min},{seed_max}], "
                          f"max_not_large={max_not_large}).")

    # Treat values >= 1e100 as infinity (they are numerical sentinels for divergence).
    df.loc[df["TrainRMSE"] >= 1e100, "TrainRMSE"] = np.inf
    df.loc[df["TestRMSE"] >= 1e100, "TestRMSE"] = np.inf

    # Cap +inf per dataset, following the draft's convention. Computed via an explicit
    # map (rather than groupby().apply()) so behavior is stable across pandas versions
    # that drop/rename the grouping column when apply() returns a same-shaped frame.
    cap_vals = {}
    for dataset_name, group in df.groupby("Dataset"):
        finite = group.loc[np.isfinite(group["TestRMSE"]), "TestRMSE"]
        if finite.empty:
            raise ValueError(f"Dataset '{dataset_name}' has no finite TestRMSE values to cap against.")
        cap_vals[dataset_name] = finite.max() + np.percentile(finite, cap_percentile)

    df["_cap_val"] = df["Dataset"].map(cap_vals)
    inf_mask = ~np.isfinite(df["TestRMSE"])
    df.loc[inf_mask, "TestRMSE"] = df.loc[inf_mask, "_cap_val"]
    df = df.drop(columns="_cap_val")

    if aggregate_repetitions:
        agg = aggregate_data_repetitions(df, log10_transform=log10_transform)
    else:
        agg = df[["Dataset", "TrainSize", "PopulationSize", "Generations", "TestRMSE"]].copy()
        if log10_transform:
            agg["log10_TestRMSE"] = np.log10(agg["TestRMSE"].clip(lower=1e-12))

    return agg


def grid_completeness(agg: pd.DataFrame) -> pd.DataFrame:
    """Report, per dataset, how complete the factorial grid is (diagnostic only).
    Full-factorial ANOVA below is exact when the grid is balanced; this table tells
    you how much to trust that assumption for each meta-dataset."""
    rows = []
    for dataset, g in agg.groupby("Dataset"):
        n_train = g["TrainSize"].nunique()
        n_pop = g["PopulationSize"].nunique()
        n_gen = g["Generations"].nunique()
        expected = n_train * n_pop * n_gen
        observed = len(g)
        rows.append({
            "Dataset": dataset,
            "n_TrainSize_levels": n_train,
            "n_PopulationSize_levels": n_pop,
            "n_Generations_levels": n_gen,
            "expected_cells": expected,
            "observed_cells": observed,
            "completeness": observed / expected if expected else np.nan,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Exact grid ANOVA (closed-form fANOVA analogue)
# --------------------------------------------------------------------------- #

def run_anova(df_dataset: pd.DataFrame, target: str = "log10_TestRMSE") -> pd.DataFrame:
    """Compute the exact closed-form N-way ANOVA (Sobol/Hoeffding-style) decomposition
    of a dataset's aggregated grid into main effects, pairwise interactions, and the
    triple interaction, returning a table of {term, sum_sq, importance}.

    NOTE on why this is NOT done via statsmodels' saturated regression + F-test:
    after aggregating repetitions to one median value per (TrainSize, PopulationSize,
    Generations) cell, a "T*P*G" categorical regression is saturated (as many
    parameters as data points) whenever the grid is a complete factorial -- residual
    df = 0, so F-tests divide by zero. There is no "pure error" term here because we
    deliberately collapsed repetitions to a single number per cell (matching the
    draft's heatmaps). The classical fix, used throughout, is to skip significance
    testing altogether and compute the *exact* variance decomposition directly from
    the grid cell means -- this is the discrete/tabulated analogue of functional
    ANOVA and requires the grid to be a COMPLETE factorial (every (T,P,G) combo
    present exactly once). Use grid_completeness() to check this before trusting the
    output; incomplete grids will raise here.
    """
    d = df_dataset.copy()
    pivot = d.pivot_table(
        index="TrainSize", columns=["PopulationSize", "Generations"], values=target
    )
    # Full pivot must be dense (no NaNs) -- i.e. a genuinely complete factorial grid.
    if pivot.isna().any().any():
        raise ValueError(
            "Incomplete factorial grid: cannot compute the exact ANOVA decomposition "
            "for this dataset. Check grid_completeness() output -- some (TrainSize, "
            "PopulationSize, Generations) combinations are missing."
        )

    t_levels = pivot.index.to_numpy()
    p_levels = np.array(sorted(d["PopulationSize"].unique()))
    g_levels = np.array(sorted(d["Generations"].unique()))
    n_t, n_p, n_g = len(t_levels), len(p_levels), len(g_levels)

    # Build the dense 3D tensor y[i, j, k] explicitly (safer than relying on pivot's
    # column ordering matching p_levels/g_levels exactly).
    y = np.empty((n_t, n_p, n_g))
    lookup = d.set_index(["TrainSize", "PopulationSize", "Generations"])[target]
    for a, t in enumerate(t_levels):
        for b, pl in enumerate(p_levels):
            for c, gl in enumerate(g_levels):
                y[a, b, c] = lookup.loc[(t, pl, gl)]

    mu = y.mean()
    main_T = y.mean(axis=(1, 2)) - mu                      # shape (n_t,)
    main_P = y.mean(axis=(0, 2)) - mu                      # shape (n_p,)
    main_G = y.mean(axis=(0, 1)) - mu                      # shape (n_g,)

    inter_TP = y.mean(axis=2) - mu - main_T[:, None] - main_P[None, :]           # (n_t, n_p)
    inter_TG = y.mean(axis=1) - mu - main_T[:, None] - main_G[None, :]           # (n_t, n_g)
    inter_PG = y.mean(axis=0) - mu - main_P[:, None] - main_G[None, :]           # (n_p, n_g)

    triple = (
        y - mu
        - main_T[:, None, None] - main_P[None, :, None] - main_G[None, None, :]
        - inter_TP[:, :, None] - inter_TG[:, None, :] - inter_PG[None, :, :]
    )

    ss_T = n_p * n_g * np.sum(main_T ** 2)
    ss_P = n_t * n_g * np.sum(main_P ** 2)
    ss_G = n_t * n_p * np.sum(main_G ** 2)
    ss_TP = n_g * np.sum(inter_TP ** 2)
    ss_TG = n_p * np.sum(inter_TG ** 2)
    ss_PG = n_t * np.sum(inter_PG ** 2)
    ss_TPG = np.sum(triple ** 2)

    terms = {
        "TrainSize": ss_T,
        "PopulationSize": ss_P,
        "Generations": ss_G,
        "TrainSize:PopulationSize": ss_TP,
        "TrainSize:Generations": ss_TG,
        "PopulationSize:Generations": ss_PG,
        "TrainSize:PopulationSize:Generations": ss_TPG,
    }
    total_ss = sum(terms.values())
    # Sanity check: total_ss should equal sum((y - mu)**2) exactly for a complete grid.
    total_ss_direct = np.sum((y - mu) ** 2)
    if not np.isclose(total_ss, total_ss_direct, rtol=1e-6, atol=1e-9):
        raise RuntimeError(
            f"ANOVA decomposition failed sanity check (sum of terms={total_ss} != "
            f"total variance={total_ss_direct}); this should not happen for a "
            f"complete balanced grid -- please report."
        )

    table = pd.DataFrame({
        "term": list(terms.keys()),
        "sum_sq": list(terms.values()),
    })
    table["importance"] = table["sum_sq"] / total_ss if total_ss > 0 else np.nan
    return table


# --------------------------------------------------------------------------- #
# 3. Exact Shapley apportionment of the ANOVA variance components
# --------------------------------------------------------------------------- #

def shapley_from_anova(anova_table: pd.DataFrame) -> pd.Series:
    """Given the ANOVA sum_sq table from run_anova(), compute exact Shapley values
    apportioning total explained variance (excluding Residual) among the three
    hyperparameters TrainSize (T), PopulationSize (P), Generations (G).

    We treat each ANOVA term as belonging to the subset of hyperparameters that
    index it (e.g. 'TrainSize:Generations' belongs to {T, G}). The cooperative
    "variance game" value of a coalition S is the sum of sum_sq of all terms whose
    index set is a subset of S:  v(S) = sum_{term: term_vars subseteq S} sum_sq(term)
    v(empty) = 0. Shapley values are then computed exactly over the 3! = 6 orderings.
    """
    ss = anova_table.set_index("term")["sum_sq"]

    term_to_vars = {
        "TrainSize": frozenset({"T"}),
        "PopulationSize": frozenset({"P"}),
        "Generations": frozenset({"G"}),
        "TrainSize:PopulationSize": frozenset({"T", "P"}),
        "TrainSize:Generations": frozenset({"T", "G"}),
        "PopulationSize:Generations": frozenset({"P", "G"}),
        "TrainSize:PopulationSize:Generations": frozenset({"T", "P", "G"}),
    }

    players = ["T", "P", "G"]

    def v(subset: frozenset) -> float:
        return sum(
            ss.get(term, 0.0)
            for term, vars_ in term_to_vars.items()
            if vars_.issubset(subset)
        )

    shapley = {p: 0.0 for p in players}
    n = len(players)
    for perm in itertools.permutations(players):
        coalition: set = set()
        for p in perm:
            before = v(frozenset(coalition))
            coalition.add(p)
            after = v(frozenset(coalition))
            shapley[p] += (after - before)
    for p in players:
        shapley[p] /= math.factorial(n)

    total_ss = ss.sum()  # includes residual; Shapley values sum to v(full set) = explained SS
    result = pd.Series(shapley).rename({"T": "TrainSize", "P": "PopulationSize", "G": "Generations"})
    result_norm = result / total_ss if total_ss > 0 else result * np.nan
    out = pd.concat(
        [result.rename("shapley_sum_sq"), result_norm.rename("shapley_importance")],
        axis=1,
    )
    out.index.name = "hyperparameter"
    return out.reset_index()


# --------------------------------------------------------------------------- #
# 4. Optional surrogate + TreeSHAP for visual dependence diagnostics
# --------------------------------------------------------------------------- #

class ExactLookupRegressor(BaseEstimator, RegressorMixin):
    """An exact lookup estimator that stores X and y in fit time.
    
    Predict time looks up exact matching rows from X to retrieve y.
    Raises KeyError if a row is not present in the stored lookup table.
    """
    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.X_index_ = X.copy()
        # Create a indexed look-up table mapping feature tuples to y
        self.lookup_ = pd.Series(y, index=pd.MultiIndex.from_frame(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.X_index_.columns)
        
        idx = pd.MultiIndex.from_frame(X)
        missing = idx[~idx.isin(self.lookup_.index)]
        if len(missing) > 0:
            raise KeyError(
                f"Attempted to predict on {len(missing)} sample(s) not found in exact lookup table: {missing[0]}"
            )
        
        return self.lookup_.loc[idx].values



def surrogate_shap_dependence(
    df_dataset: pd.DataFrame,
    target: str = "log10_TestRMSE",
    n_estimators: int = 500,
    random_state: int = 0,
):
    """Fit a RandomForest surrogate on log10(hyperparameters) -> log10(TestRMSE) for
    ONE dataset's grid, and return (shap_values, X) for dependence-plot diagnostics.

    This is a complementary, non-exact companion to the closed-form ANOVA/Shapley
    analysis above -- useful for showing direction/shape of effects (e.g. via
    shap.dependence_plot), not for extrapolation or for the headline importance
    numbers, which should come from run_anova / shapley_from_anova.
    """
    import shap
    from sklearn.ensemble import RandomForestRegressor

    d = df_dataset.copy()
    X = pd.DataFrame({
        "log10_TrainSize": np.log10(d["TrainSize"]),
        "log10_PopulationSize": np.log10(d["PopulationSize"]),
        "log10_Generations": np.log10(d["Generations"]),
    })
    y = d[target].values

    model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    model.fit(X, y)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    shap_interaction_values = explainer.shap_interaction_values(X, y)

    main_effects = np.median(np.diagonal(shap_interaction_values, axis1=1, axis2=2), axis=0)
    interaction_effects = np.median(shap_interaction_values, axis=0)

    # put together
    shap_values_series = pd.Series({
        "TrainSize": main_effects[0],
        "PopulationSize": main_effects[1],
        "Generations": main_effects[2],
        "TrainSize:PopulationSize": interaction_effects[0, 1],
        "TrainSize:Generations": interaction_effects[0, 2],
        "PopulationSize:Generations": interaction_effects[1, 2],
    })

    return shap_values, X, model, shap_values_series


def surrogate_shap_dependence_exact(
    df_dataset: pd.DataFrame,
    target: str = "log10_TestRMSE",
):
    """Computes exact Shapley values using an ExactLookupRegressor on the exact dataset points."""
    import shap

    d = df_dataset.copy()
    X = pd.DataFrame({
        "log10_TrainSize": np.log10(d["TrainSize"]),
        "log10_PopulationSize": np.log10(d["PopulationSize"]),
        "log10_Generations": np.log10(d["Generations"]),
    })
    y = d[target].values

    model = ExactLookupRegressor()
    model.fit(X, y)

    # Use shap.Explainer or shap.ExactExplainer for exact Shapley calculations on tabular data
    explainer = shap.ExactExplainer(model.predict, X)
    shap_values = explainer(X)

    return shap_values, X, model

# SCATTER SHAP DEPENDENCE GRID PLOT


def plot_scatter_shap_dependence_grid_plot(
    shap_values_dict: dict[str, Any], # key is meta_label + regression_dataset, value is (shap_values, X, model)
    meta_labels: list[str],
    regression_datasets: list[str],
    outdir: Path,
    meta_labels_to_exclude: list,
    meta_labels_to_rename: dict,
):
    """Given a dict of (shap_values, X, model) for multiple meta-datasets and regression datasets, produce a grid of scatter plots showing the shapley value for each HP value.
    Each row is a meta-dataset, each column is a combination regression dataset - hyperparameter.
    The output is saved to the specified outdir. The x-axis is the hyperparameter value, the y-axis is the shapley value.
    The title of each subplot indicates the regression dataset and hyperparameter (only top row).
    Last column on the right we annotate the meta-dataset label.
    """
    import matplotlib.pyplot as plt

    # exclude from meta_labels if specified
    if meta_labels_to_exclude:
        meta_labels = [ml for ml in meta_labels if ml not in meta_labels_to_exclude]
        # also filter the shap_values_dict to only include the remaining meta_labels, where a key is of the form meta_label + '_' + regression_dataset and the regression dataset can include _ in the name, while meta_label can include whitespace in the name
        shap_values_dict = {k: v for k, v in shap_values_dict.items() if k.split('_')[0] not in meta_labels_to_exclude}
    # rename meta_labels if specified
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(ml, ml) for ml in meta_labels]
        # also rename the keys in shap_values_dict accordingly
        shap_values_dict = {meta_labels_to_rename.get(k.split('_')[0], k.split('_')[0]) + '_' + '_'.join(k.split('_')[1:]): v for k, v in shap_values_dict.items()}

    hp_names = ["TrainSize", "PopulationSize", "Generations"]

    fig, axes = plt.subplots(
        len(meta_labels), len(regression_datasets) * len(hp_names),
        figsize=(len(regression_datasets) * len(hp_names) * 4, len(meta_labels) * 3),
        sharey=False,
    )
    # ensure axes is always 2-D
    if len(meta_labels) == 1:
        axes = axes[np.newaxis, :]
    if len(regression_datasets) * len(hp_names) == 1:
        axes = axes[:, np.newaxis]

    for i, meta_label in enumerate(meta_labels):
        for j, reg_dataset in enumerate(regression_datasets):
            key = f"{meta_label}_{reg_dataset}"
            for k, hp in enumerate(hp_names):
                ax = axes[i, j * len(hp_names) + k]
                if key not in shap_values_dict:
                    ax.set_visible(False)
                    continue
                shap_values, X, model = shap_values_dict[key]
                col_name = f"log10_{hp}"
                col_idx = list(X.columns).index(col_name)
                # revert log10 for plotting
                x_vals = np.power(10, X[col_name]).values
                y_vals = shap_values.values[:, col_idx]
                ax.scatter(x_vals, y_vals, alpha=0.6, s=15, linewidths=0)
                ax.axhline(0, color='gray', linewidth=0.5, linestyle='--')
                xs = np.unique(x_vals)
                # Grid and ticks
                ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
                ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)

                if 5000 in xs.round().astype(int):
                    ax.set_xscale("log", base=10)
                    ax.set_xticks([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
                    ax.set_xticklabels([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
                    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
                if not 5000 in xs.round().astype(int) and 1000 in xs.round().astype(int):
                    ax.set_xscale("log", base=10)
                    ax.set_xticks([10, 20, 50, 100, 200, 500, 1000])
                    ax.set_xticklabels([10, 20, 50, 100, 200, 500, 1000])
                    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
                if not 5000 in xs.round().astype(int) and not 1000 in xs.round().astype(int) and 500 in xs.round().astype(int):
                    ax.set_xscale("log", base=10)
                    ax.set_xticks([50, 100, 200, 500])
                    ax.set_xticklabels([50, 100, 200, 500])
                    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

                if i == 0:
                    ax.set_title(f"{DATASET_ALIASES.get(reg_dataset, reg_dataset)}", fontsize=8)
                if i == len(meta_labels) - 1:
                    ax.set_xlabel(_HP_DISPLAY.get(hp, hp), fontsize=8)
                else:
                    ax.set_xlabel("")
                if j == 0 and k == 0:
                    ax.set_ylabel("SHAP value", fontsize=8)
                else:
                    ax.set_ylabel("")
                if j == len(regression_datasets) - 1 and k == len(hp_names) - 1:
                    ax.annotate(meta_label.upper(), xy=(1.05, 0.5), xycoords='axes fraction',
                                ha='left', va='center', fontsize=9, rotation=270)

    plt.tight_layout()
    out_path = outdir / ("shap_dependence_grid" + EXT)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_scatter_shap_dependence_grid_plot_only_one_meta_label(
    shap_values_dict: dict[str, Any], # key is meta_label + regression_dataset, value is (shap_values, X, model)
    meta_label: str,
    regression_datasets: list[str],
    outdir: Path,
):
    """Identical to plot_scatter_shap_dependence_grid_plot(), but only for a single meta_label. This is useful for generating a grid of plots for a single meta-dataset, where each row is a regression dataset and each column is a hyperparameter. The output is saved to the specified outdir. The x-axis is the hyperparameter value, the y-axis is the shapley value.
    """
    import matplotlib.pyplot as plt

    hp_names = ["TrainSize", "PopulationSize", "Generations"]

    fig, axes = plt.subplots(
        len(regression_datasets), len(hp_names),
        figsize=(len(hp_names) * 4, len(regression_datasets) * 3),
        sharey=False,
    )
    # ensure axes is always 2-D
    if len(regression_datasets) == 1:
        axes = axes[np.newaxis, :]
    if len(hp_names) == 1:
        axes = axes[:, np.newaxis]

    for i, reg_dataset in enumerate(regression_datasets):
        key = f"{meta_label}_{reg_dataset}"
        for j, hp in enumerate(hp_names):
            ax = axes[i, j]
            if key not in shap_values_dict:
                ax.set_visible(False)
                continue
            shap_values, X, model = shap_values_dict[key]
            col_name = f"log10_{hp}"
            col_idx = list(X.columns).index(col_name)
            # revert log10 for plotting
            x_vals = np.power(10, X[col_name]).values
            y_vals = shap_values.values[:, col_idx]
            ax.scatter(x_vals, y_vals, alpha=0.6, s=15, linewidths=0)
            ax.axhline(0, color='gray', linewidth=0.5, linestyle='--')
            xs = np.unique(x_vals)
            # Grid and ticks
            ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
            ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)
            
            if 5000 in xs.round().astype(int):
                ax.set_xscale("log", base=10)
                ax.set_xticks([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
                ax.set_xticklabels([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            elif not 5000 in xs.round().astype(int) and 1000 in xs.round().astype(int):
                ax.set_xscale("log", base=10)
                ax.set_xticks([10, 20, 50, 100, 200, 500, 1000])
                ax.set_xticklabels([10, 20, 50, 100, 200, 500, 1000])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            elif not 5000 in xs.round().astype(int) and not 1000 in xs.round().astype(int) and 500 in xs.round().astype(int):
                ax.set_xscale("log", base=10)
                ax.set_xticks([50, 100, 200, 500])
                ax.set_xticklabels([50, 100, 200, 500])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

            if i == len(regression_datasets) - 1:
                ax.set_xlabel(_HP_DISPLAY.get(hp, hp), fontsize=18)
            else:
                ax.set_xlabel("")
            if j == 0:
                ax.set_ylabel("SHAP value", fontsize=18)
            else:
                ax.set_ylabel("")
            if j == len(hp_names) - 1:
                ax.annotate(f"{DATASET_ALIASES.get(reg_dataset, reg_dataset)}", xy=(1.05, 0.5), xycoords='axes fraction', ha='left', va='center', fontsize=22, rotation=270)

    fig.suptitle(f"SHAP Dependence Plots", fontsize=22)
    plt.tight_layout()
    out_path = outdir / (f"shap_dependence_grid_{meta_label}" + EXT)
    plt.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return out_path

# SCATTER SHAP DEPENDENCE GRID PLOT PAIRS (for interaction effects)

def plot_scatter_shap_dependence_grid_plot_pairs(
    shap_values_dict: dict[str, Any],  # key: meta_label + '_' + reg_dataset -> (shap_values, X, model)
    meta_labels: list[str],
    regression_datasets: list[str],
    outdir: Path,
    meta_labels_to_exclude: list,
    meta_labels_to_rename: dict,
):
    """Produces a grid of SHAP interaction dependence scatter plots across HP pairs.
    
    Pairs evaluated:
    1. TrainSize (x) colored by PopulationSize
    2. TrainSize (x) colored by Generations
    3. PopulationSize (x) colored by Generations
    
    Features a single shared horizontal colorbar at the bottom.
    """

    # exclude from meta_labels if specified
    if meta_labels_to_exclude:
        meta_labels = [ml for ml in meta_labels if ml not in meta_labels_to_exclude]
        # also filter the shap_values_dict to only include the remaining meta_labels, where a key is of the form meta_label + '_' + regression_dataset and the regression dataset can include _ in the name, while meta_label can include whitespace in the name
        shap_values_dict = {k: v for k, v in shap_values_dict.items() if k.split('_')[0] not in meta_labels_to_exclude}
    # rename meta_labels if specified
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(ml, ml) for ml in meta_labels]
        # also rename the keys in shap_values_dict accordingly
        shap_values_dict = {meta_labels_to_rename.get(k.split('_')[0], k.split('_')[0]) + '_' + '_'.join(k.split('_')[1:]): v for k, v in shap_values_dict.items()}

    hp_pairs = [
        ("TrainSize", "PopulationSize"),
        ("TrainSize", "Generations"),
        ("PopulationSize", "Generations"),
    ]
    # automatically derive grid values as sorted list in ascending order withouth duplicates from all the hyperparameter values in the shap_values_dict
    grid_values = set()
    for (shap_values, X, model) in shap_values_dict.values():
        for hp in ["TrainSize", "PopulationSize", "Generations"]:
            grid_values.update(np.power(10, X[f"log10_{hp}"]).round().astype(int).values)
    grid_values = sorted([round(int(gg)) for gg in list(grid_values)])
    
    # Unified colormap setup
    cmap = plt.cm.viridis
    norm = mcolors.LogNorm(vmin=min(grid_values), vmax=max(grid_values))

    n_rows = len(meta_labels)
    n_cols = len(regression_datasets) * len(hp_pairs)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * 3.5, n_rows * 3.0),
        sharey=False,
    )

    # Ensure 2D array representation
    axes = np.atleast_2d(axes)
    if axes.shape[0] != n_rows:
        axes = axes.T

    for i, meta_label in enumerate(meta_labels):
        for j, reg_dataset in enumerate(regression_datasets):
            key = f"{meta_label}_{reg_dataset}"
            for k, (hp_primary, hp_color) in enumerate(hp_pairs):
                col_idx = j * len(hp_pairs) + k
                ax = axes[i, col_idx]

                if key not in shap_values_dict:
                    ax.set_visible(False)
                    continue

                shap_values, X, _ = shap_values_dict[key]

                # Convert primary and coloring features back from log10 scale
                col_primary = f"log10_{hp_primary}"
                col_color = f"log10_{hp_color}"

                col_idx_shap = list(X.columns).index(col_primary)

                x_vals = np.power(10, X[col_primary]).round().astype(int).values
                c_vals = np.power(10, X[col_color]).round().astype(int).values
                y_vals = shap_values.values[:, col_idx_shap]

                sc = ax.scatter(
                    x_vals,
                    y_vals,
                    c=c_vals,
                    cmap=cmap,
                    norm=norm,
                    alpha=0.75,
                    s=18,
                    linewidths=0,
                )
                ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

                # Configure Axis Formatting & Scale
                ax.grid(True, axis="both", which="major", color="gray", linestyle="--", linewidth=0.5)
                ax.tick_params(axis="both", which="both", reset=False, bottom=False, top=False, left=False, right=False)

                xs = np.unique(x_vals)
                if 5000 in xs.round().astype(int):
                    ticks = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
                elif 1000 in xs.round().astype(int):
                    ticks = [10, 20, 50, 100, 200, 500, 1000]
                else:
                    ticks = [50, 100, 200, 500]

                ax.set_xscale("log", base=10)
                ax.set_xticks(ticks)
                ax.set_xticklabels(ticks, fontsize=7)
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

                # Top title labels
                if i == 0:
                    dataset_alias = DATASET_ALIASES.get(reg_dataset, reg_dataset)
                    ax.set_title(
                        f"{dataset_alias}",
                        fontsize=8,
                    )

                # Bottom x-axis labels
                if i == len(meta_labels) - 1:
                    ax.set_xlabel(_HP_DISPLAY.get(hp_primary, hp_primary) + f" (coloured by {_HP_DISPLAY.get(hp_color, hp_color)})", fontsize=8)
                else:
                    ax.set_xlabel("")

                # Left y-axis label
                if j == 0 and k == 0:
                    ax.set_ylabel("SHAP value", fontsize=8)
                else:
                    ax.set_ylabel("")

                # Right metadata label annotation
                if j == len(regression_datasets) - 1 and k == len(hp_pairs) - 1:
                    ax.annotate(
                        meta_label.upper(),
                        xy=(1.05, 0.5),
                        xycoords="axes fraction",
                        ha="left",
                        va="center",
                        fontsize=9,
                        rotation=270,
                    )

    # Adjust layout to make tight room for the bottom colorbar
    plt.tight_layout(rect=[0, 0.08, 0.98, 1.0])

    # Add shared horizontal colorbar at the bottom
    cbar_ax = fig.add_axes([0.15, 0.05, 0.70, 0.02])  # [left, bottom, width, height]
    # force colorbar to only show the given grid_values as ticks, and label them with the actual values (not log10)
    cbar = fig.colorbar(
        sc,
        cax=cbar_ax,
        orientation="horizontal",
        ticks=grid_values,
        format=matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x)}")
    )
    #cbar.ax.set_xticklabels([str(v) for v in grid_values], fontsize=8)
    cbar.set_label("Interaction Hyperparameter Value", fontsize=9, labelpad=3)

    out_path = outdir / ("shap_dependence_pairs_grid" + EXT)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_scatter_shap_dependence_grid_plot_pairs_only_one_meta_label(
    shap_values_dict: dict[str, Any],  # key: meta_label + '_' + reg_dataset -> (shap_values, X, model)
    meta_label: str,
    regression_datasets: list[str],
    outdir: Path,
):
    """Identical to plot_scatter_shap_dependence_grid_plot_pairs(), but only for a single meta_label. This is useful for generating a grid of plots for a single meta-dataset, where each row is a regression dataset and each column is a hyperparameter pair. The output is saved to the specified outdir. The x-axis is the hyperparameter value, the y-axis is the shapley value.
    """

    hp_pairs = [
        ("TrainSize", "PopulationSize"),
        ("TrainSize", "Generations"),
        ("PopulationSize", "Generations"),
    ]
    # automatically derive grid values as sorted list in ascending order withouth duplicates from all the hyperparameter values in the shap_values_dict
    grid_values = set()
    for (shap_values, X, model) in shap_values_dict.values():
        for hp in ["TrainSize", "PopulationSize", "Generations"]:
            grid_values.update(np.power(10, X[f"log10_{hp}"]).round().astype(int).values)
    grid_values = sorted([round(int(gg)) for gg in list(grid_values)])
    
    # Unified colormap setup
    cmap = plt.cm.viridis
    norm = mcolors.LogNorm(vmin=min(grid_values), vmax=max(grid_values))

    n_rows = len(regression_datasets)
    n_cols = len(hp_pairs)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * 3.5, n_rows * 3.0),
        sharey=False,
    )

    # Ensure 2D array representation
    axes = np.atleast_2d(axes)
    if axes.shape[0] != n_rows:
        axes = axes.T

    for i, reg_dataset in enumerate(regression_datasets):
        key = f"{meta_label}_{reg_dataset}"
        for j, (hp_primary, hp_color) in enumerate(hp_pairs):
            ax = axes[i, j]

            if key not in shap_values_dict:
                ax.set_visible(False)
                continue

            shap_values, X, _ = shap_values_dict[key]

            # Convert primary and coloring features back from log10 scale
            col_primary = f"log10_{hp_primary}"
            col_color = f"log10_{hp_color}"

            col_idx_shap = list(X.columns).index(col_primary)

            x_vals = np.power(10, X[col_primary]).values
            c_vals = np.power(10, X[col_color]).values
            y_vals = shap_values.values[:, col_idx_shap]

            sc = ax.scatter(
                x_vals,
                y_vals,
                c=c_vals,
                cmap=cmap,
                norm=norm,
                alpha=0.75,
                s=18,
                linewidths=0,
            )
            ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

            # Configure Axis Formatting & Scale
            ax.grid(True, axis="both", which="major", color="gray", linestyle="--", linewidth=0.5)
            ax.tick_params(axis="both", which="both", reset=False, bottom=False, top=False, left=False, right=False)

            xs = np.unique(x_vals)
            if 5000 in xs.round().astype(int):
                ticks = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
            elif 1000 in xs.round().astype(int):
                ticks = [10, 20, 50, 100, 200, 500, 1000]
            else:
                ticks = [50, 100, 200, 500]

            ax.set_xscale("log", base=10)
            ax.set_xticks(ticks)
            ax.set_xticklabels(ticks, fontsize=7)
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

            # Bottom x-axis labels
            if i == len(regression_datasets) - 1:
                ax.set_xlabel(_HP_DISPLAY.get(hp_primary, hp_primary) + f" (coloured by {_HP_DISPLAY.get(hp_color, hp_color)})", fontsize=15)
            else:
                ax.set_xlabel("")

            # Left y-axis label
            if j == 0:
                ax.set_ylabel("SHAP value", fontsize=18)
            else:
                ax.set_ylabel("")

            # Right metadata label annotation
            if j == len(hp_pairs) - 1:
                ax.annotate(
                    DATASET_ALIASES.get(reg_dataset, reg_dataset),
                    xy=(1.05, 0.5),
                    xycoords="axes fraction",
                    ha="left",
                    va="center",
                    fontsize=22,
                    rotation=270,
                )

    # Adjust layout to make tight room for the bottom colorbar
    plt.tight_layout(rect=[0, 0.08, 0.98, 1.0])

    # Add shared horizontal colorbar at the bottom, colorbar is overlapping with the bottom row of plots, so we need to adjust the layout to make room for it
    cbar_ax = fig.add_axes([0.15, -0.05, 0.70, 0.02])  # [left, bottom, width, height]
    cbar = fig.colorbar(
        sc,
        cax=cbar_ax,
        orientation="horizontal",
        ticks=grid_values,
    )
    cbar.ax.set_xticklabels([str(v) for v in grid_values], fontsize=12)
    cbar.set_label("Interaction Hyperparameter Value", fontsize=15, labelpad=5)
    plt.tight_layout()
    # put the title a bit upper because it is overlapping with the top row!
    fig.suptitle(f"SHAP Dependence Plots (Pairs)", fontsize=22, y=1.02)
    out_path = outdir / (f"shap_dependence_pairs_grid_{meta_label}" + EXT)
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out_path

# --------------------------------------------------------------------------- #
# 5. Cross-meta-dataset comparison of importance structure
# --------------------------------------------------------------------------- #

def analyze_one_meta_dataset(agg: pd.DataFrame, label: str) -> Dict[str, pd.DataFrame]:
    """Run ANOVA + Shapley per Dataset (PHY/PBC/PKR/...) within one meta-dataset,
    tagging every output row with the meta-dataset label for later comparison."""
    anova_frames, shapley_frames = [], []
    for dataset_name, g in agg.groupby("Dataset"):
        n_levels = [g[c].nunique() for c in HP_COLS]
        if any(n < 2 for n in n_levels):
            print(f"[skip] {label}/{dataset_name}: fewer than 2 levels in some "
                  f"hyperparameter, cannot fit full-factorial ANOVA.")
            continue

        anova_tab = run_anova(g)
        anova_tab.insert(0, "meta_dataset", label)
        anova_tab.insert(1, "regression_dataset", dataset_name)
        anova_frames.append(anova_tab)

        shap_tab = shapley_from_anova(anova_tab)
        shap_tab.insert(0, "meta_dataset", label)
        shap_tab.insert(1, "regression_dataset", dataset_name)
        shapley_frames.append(shap_tab)

    anova_all = pd.concat(anova_frames, ignore_index=True) if anova_frames else pd.DataFrame()
    shapley_all = pd.concat(shapley_frames, ignore_index=True) if shapley_frames else pd.DataFrame()
    return {"anova": anova_all, "shapley": shapley_all}


def compare_importance_rankings(shapley_tables: Dict[str, pd.DataFrame], use_extra_reg_datasets: bool, meta_labels_to_exclude: List[str] = None, meta_labels_to_rename: Dict[str, str] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Given {label: shapley_df} for several independently-analyzed meta-datasets,
    build a (regression_dataset, hyperparameter) x meta_dataset importance matrix,
    plus pairwise Spearman rank correlations of hyperparameter importance between
    every pair of meta-datasets, per regression dataset.
    """

    shapley_tables = {
        (meta_labels_to_rename.get(label, label) if meta_labels_to_rename else label): df
        for label, df in shapley_tables.items()
        if meta_labels_to_exclude is None or label not in meta_labels_to_exclude
    }

    all_shap = pd.concat(shapley_tables.values(), ignore_index=True)
    # drop rows concerning meta-datasets that were excluded
    if meta_labels_to_exclude:
        all_shap = all_shap[~all_shap["meta_dataset"].isin(meta_labels_to_exclude)]
    
    # filter regression_dataset for the ones only in MAIN_DATASETS
    if not use_extra_reg_datasets:
        all_shap = all_shap[all_shap["regression_dataset"].isin(MAIN_DATASETS)]
    else:
        all_shap = all_shap[all_shap["regression_dataset"].isin(EXTRA_DATASETS)]
    # rename meta_dataset column to match the keys in shapley_tables
    all_shap["meta_dataset"] = all_shap["meta_dataset"].map(lambda x: meta_labels_to_rename.get(x, x) if meta_labels_to_rename else x)
    pivot = all_shap.pivot_table(
        index=["regression_dataset", "hyperparameter"],
        columns="meta_dataset",
        values="shapley_importance",
    )

    corr_rows = []
    labels = list(shapley_tables.keys())
    for reg_dataset, sub in pivot.groupby(level=0):
        sub = sub.droplevel(0)
        for a, b in itertools.combinations(labels, 2):
            if a in sub.columns and b in sub.columns:
                rho = sub[a].corr(sub[b], method="spearman")
                corr_rows.append({
                    "regression_dataset": reg_dataset,
                    "meta_dataset_A": a,
                    "meta_dataset_B": b,
                    "spearman_rho": rho,
                })
    corr_df = pd.DataFrame(corr_rows)
    return pivot, corr_df


# --------------------------------------------------------------------------- #
# 6. fANOVA-style plots (exact grid decomposition)
# --------------------------------------------------------------------------- #

_HP_DISPLAY = {
    "TrainSize": "Size",
    "PopulationSize": "Population",
    "Generations": "Generations",
}

_HP_DISPLAY_PAIRS = {
    "TrainSize": "Size",
    "PopulationSize": "Population",
    "Generations": "Generations",
    "TrainSize:PopulationSize": "Size × Population",
    "TrainSize:Generations": "Size × Generations",
    "PopulationSize:Generations": "Population × Generations",
    "TrainSize:PopulationSize:Generations": "Size × Population × Generations",
}

_HP_DISPLAY_PAIRS_ABBREVIATED = {
    "TrainSize": "S",
    "PopulationSize": "P",
    "Generations": "G",
    "TrainSize:PopulationSize": "S × P",
    "TrainSize:Generations": "S × G",
    "PopulationSize:Generations": "P × G",
    "TrainSize:PopulationSize:Generations": "S × P × G",
}

_HP_PAIRS = [
    ("TrainSize", "PopulationSize"),
    ("TrainSize", "Generations"),
    ("PopulationSize", "Generations"),
]


def _safe_fname(s: str) -> str:
    """Replace characters unsafe in filenames with underscores."""
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in s)


# SINGLE MARGINALS (single cell, all possibles, and only one meta dataset at a time)

def plot_marginals(
    df_dataset: pd.DataFrame,
    dataset_name: str,
    meta_label: str,
    outdir: Path,
    target: str = "TestRMSE",
) -> Path:
    """1D marginal-effect plots, one panel per hyperparameter (fANOVA.plot_marginal).

    For each HP the curve shows the mean of *target* at each level of that HP,
    marginalising over all other HPs.  The shaded band is ± 1 population std,
    reflecting how much the performance varies with the marginalised dimensions.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    fig.suptitle(
        f"fANOVA marginal effects\n{meta_label}  /  {dataset_name}", fontsize=10
    )

    for ax, hp in zip(axes, HP_COLS):
        grouped = df_dataset.groupby(hp)[target]
        medians = grouped.median().sort_index()
        q1s = grouped.quantile(0.25).sort_index()
        q3s = grouped.quantile(0.75).sort_index()
        xs = medians.index.values.astype(float)

        ax.fill_between(
            xs, np.log10(q1s).values, np.log10(q3s).values,
            alpha=0.25, label="25–75% quantiles",
        )
        ax.plot(xs, np.log10(medians).values, "o-", linewidth=1.5, markersize=4, label="median")
        #ax.set_xscale("log")
        ax.set_xlabel(_HP_DISPLAY[hp])
        ax.set_ylabel(r"\logTenRMSE")
        ax.set_title(hp)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    plt.tight_layout()
    out = outdir / f"marginals_{meta_label}_{_safe_fname(dataset_name)}{EXT}"
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs(
    df_all: pd.DataFrame,
    meta_labels: list,
    dataset_names: list,
    outdir: Path,
    meta_labels_to_exclude: list,
    meta_labels_to_rename: dict,
    target: str = "TestRMSE",
):
    """Grid of marginal-effect plots, one row per meta-dataset, one column per regression dataset-HP pair.  Each panel shows the median of *target* at each level of that HP,
    marginalising over all other HPs.  The shaded band is 0.25-0.75 population interquartile range, reflecting how much the performance varies with the marginalised dimensions.
    This plot is essentialy the plot_marginals plots but all condensed into a single compact grid of subplots for easier comparison across meta-datasets and regression datasets. 
    The grid is organized such that each row corresponds to a different meta-dataset (main, validation, gplearn, gomea, etc.), and each column corresponds to a different regression dataset-HP pair (1191_BNG_pbc-TrainSize, 1191_BNG_pbc-PopulationSize, etc.). 
    This allows for easy visual comparison of the marginal effects across different meta-datasets and regression datasets.
    """
    import matplotlib.pyplot as plt

    # exlucde meta-datasets if specified
    if meta_labels_to_exclude:
        meta_labels = [label for label in meta_labels if label not in meta_labels_to_exclude]
        # also exclude from df_all
        df_all = df_all[~df_all["meta_dataset"].isin(meta_labels_to_exclude)]
    # rename meta-datasets if specified
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(label, label) for label in meta_labels]
        # also rename in df_all
        df_all["meta_dataset"] = df_all["meta_dataset"].map(meta_labels_to_rename).fillna(df_all["meta_dataset"])

    df_all_aggregated = df_all.groupby(["regression_dataset", "meta_dataset"] + HP_COLS)[target].agg(["median"]).reset_index()
    # log10 of the target column
    df_all_aggregated["log10_" + target] = np.log10(df_all_aggregated["median"])
    # drop median column
    df_all_aggregated = df_all_aggregated.drop(columns=["median"])


    df_all_aggregated_2 = pd.DataFrame()
    for regression_dataset in dataset_names:
        for meta_dataset in meta_labels:
            df_subset = df_all_aggregated[(df_all_aggregated["regression_dataset"] == regression_dataset) & (df_all_aggregated["meta_dataset"] == meta_dataset)]
            df_all_aggregated_2 = pd.concat([df_all_aggregated_2, df_subset], ignore_index=True)


    df_all_aggregated_2.to_csv(outdir / "aggregated_performance_data.csv", index=False)

    hp_names = HP_COLS

    fig, axes = plt.subplots(len(meta_labels), len(dataset_names) * len(hp_names), figsize=(len(dataset_names) * len(hp_names) * 4, len(meta_labels) * 4), sharey=False)

    # define ymin and ymax for each separate regression dataset and meta-dataset to share the y-axis across all meta-datasets and HPs for that regression dataset
    ymins = {}
    ymaxs = {}

    for j in range(len(dataset_names)):
        for i in range(len(meta_labels)):
            mins = []
            maxs = []
            dataset_name = dataset_names[j]
            meta_label = meta_labels[i]
            for k in range(len(hp_names)):
                meta_label = meta_labels[i]
                dataset_name = dataset_names[j]
                hp = hp_names[k]

                df_subset = df_all[(df_all["meta_dataset"] == meta_label) & (df_all["regression_dataset"] == dataset_name)]
                grouped = df_subset.groupby(hp)[target]
                medians = grouped.median().sort_index()
                q1s = grouped.quantile(0.25).sort_index()
                q3s = grouped.quantile(0.75).sort_index()
                xs = medians.index.values.astype(float)
                mins.append((q1s).values.min())
                maxs.append((q3s).values.max())
            ymins[dataset_name + "_" + meta_label] = min(mins)
            ymaxs[dataset_name + "_" + meta_label] = max(maxs)


    for i in range(len(meta_labels)):
        for j in range(len(dataset_names)):
            for k in range(len(hp_names)):
                ax = axes[i, j * len(hp_names) + k]
                meta_label = meta_labels[i]
                dataset_name = dataset_names[j]
                hp = hp_names[k]

                df_subset = df_all[(df_all["meta_dataset"] == meta_label) & (df_all["regression_dataset"] == dataset_name)]
                grouped = df_subset.groupby(hp)[target]
                medians = grouped.median().sort_index()
                q1s = grouped.quantile(0.25).sort_index()
                q3s = grouped.quantile(0.75).sort_index()
                xs = medians.index.values.astype(float)

                # Grid and ticks
                ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
                ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)

                ax.fill_between(
                    xs, np.log10(q1s).values, np.log10(q3s).values,
                    alpha=0.25, label="25–75% quantiles",
                )
                ax.plot(xs, np.log10(medians).values, "o-", linewidth=1.5, markersize=4, label="median")
                if i == len(meta_labels) - 1:
                    ax.set_xlabel(_HP_DISPLAY[hp])
                else:
                    ax.set_xlabel("")

                
                if 5000 in xs.astype(int):
                    ax.set_xscale("log", base=10)
                    ax.set_xticks([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
                    ax.set_xticklabels([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
                    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
                if not 5000 in xs.astype(int) and 1000 in xs.astype(int):
                    ax.set_xscale("log", base=10)
                    ax.set_xticks([10, 20, 50, 100, 200, 500, 1000])
                    ax.set_xticklabels([10, 20, 50, 100, 200, 500, 1000])
                    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
                if not 5000 in xs.astype(int) and not 1000 in xs.astype(int) and 500 in xs.astype(int):
                    ax.set_xscale("log", base=10)
                    ax.set_xticks([50, 100, 200, 500])
                    ax.set_xticklabels([50, 100, 200, 500])
                    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

                ax.set_ylim(np.log10(ymins[dataset_name + "_" + meta_label]), np.log10(ymaxs[dataset_name + "_" + meta_label]))
                
                if j == 0 and k == 0:
                    ax.set_ylabel(r"\logTenRMSE")
                if i == 0:
                    ax.set_title(f"{DATASET_ALIASES.get(dataset_name, dataset_name)}")
                if j == len(dataset_names) - 1 and k == len(hp_names) - 1:
                    # put meta-label on the right side of the plot
                    ax.annotate(meta_label.upper(), xy=(1.05, 0.5), xycoords='axes fraction', fontsize=10, ha='left', va='center', rotation=270)
                #ax.legend(fontsize=7)


    plt.tight_layout()
    out = outdir / f"marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs{EXT}"
    plt.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs_only_one_meta_label(
    df_all: pd.DataFrame,
    meta_label: str,
    dataset_names: list,
    outdir: Path,
    target: str = "TestRMSE",
):
    """
    This is same function as plot_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs, absolutely identical, but it shows only one meta-dataset (meta-label), so in this case, we have that the rows are the regression datasets, and the column are the hyperparameters.
    This is useful for comparing the marginal effects across different regression datasets for a single meta-dataset in a more compact way.
    """
    import matplotlib.pyplot as plt

    hp_names = HP_COLS

    fig, axes = plt.subplots(len(dataset_names), len(hp_names), figsize=(len(hp_names) * 4, len(dataset_names) * 4), sharey=False)

    # define ymin and ymax for each separate regression dataset and meta-dataset to share the y-axis across all meta-datasets and HPs for that regression dataset
    ymins = {}
    ymaxs = {}

    for i in range(len(dataset_names)):
        for j in range(len(hp_names)):
            mins = []
            maxs = []
            dataset_name = dataset_names[i]
            hp = hp_names[j]
            df_subset = df_all[(df_all["meta_dataset"] == meta_label) & (df_all["regression_dataset"] == dataset_name)]
            grouped = df_subset.groupby(hp)[target]
            medians = grouped.median().sort_index()
            q1s = grouped.quantile(0.0).sort_index()
            q3s = grouped.quantile(0.85).sort_index()
            xs = medians.index.values.astype(float)
            mins.append((q1s).values.min())
            maxs.append((q3s).values.max())
        ymins[dataset_name + "_" + meta_label] = min(mins)
        ymaxs[dataset_name + "_" + meta_label] = max(maxs)


    for i in range(len(dataset_names)):
        for j in range(len(hp_names)):
            ax = axes[i, j]
            dataset_name = dataset_names[i]
            hp = hp_names[j]

            df_subset = df_all[(df_all["meta_dataset"] == meta_label) & (df_all["regression_dataset"] == dataset_name)]
            grouped = df_subset.groupby(hp)[target]
            medians = grouped.median().sort_index()
            q1s = grouped.quantile(0.25).sort_index()
            q3s = grouped.quantile(0.75).sort_index()
            xs = medians.index.values.astype(float)

            # Grid and ticks
            ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
            ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)

            ax.fill_between(
                xs, np.log10(q1s).values, np.log10(q3s).values,
                alpha=0.25, label="25–75% quantiles",
            )
            ax.plot(xs, np.log10(medians).values, "o-", linewidth=1.5, markersize=4, label="median")

            if 5000 in xs.astype(int):
                ax.set_xscale("log", base=10)
                ax.set_xticks([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
                ax.set_xticklabels([10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            if not 5000 in xs.astype(int) and 1000 in xs.astype(int):
                ax.set_xscale("log", base=10)
                ax.set_xticks([10, 20, 50, 100, 200, 500, 1000])
                ax.set_xticklabels([10, 20, 50, 100, 200, 500, 1000])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            if not 5000 in xs.astype(int) and not 1000 in xs.astype(int) and 500 in xs.astype(int):
                ax.set_xscale("log", base=10)
                ax.set_xticks([50, 100, 200, 500])
                ax.set_xticklabels([50, 100, 200, 500])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
                ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())

            ax.set_ylim(np.log10(ymins[dataset_name + "_" + meta_label]), np.log10(ymaxs[dataset_name + "_" + meta_label]))

            
            if j == 0:
                ax.set_ylabel(r"\logTenRMSE", fontsize=18)
            else:
                ax.set_ylabel("")
                ax.set_yticklabels([])
            if i == len(dataset_names) - 1:
                ax.set_xlabel(_HP_DISPLAY[hp], fontsize=18)
            else:
                ax.set_xlabel("")
                ax.set_xticklabels([])
            if j == len(hp_names) - 1:
                # put meta-label on the right side of the plot
                ax.annotate(f"{DATASET_ALIASES.get(dataset_name, dataset_name)}", xy=(1.05, 0.5), xycoords='axes fraction', fontsize=22, ha='left', va='center', rotation=270)
            #ax.legend(fontsize=7)
    fig.suptitle(f"fANOVA marginal effects", fontsize=24)

    plt.tight_layout()
    out = outdir / f"marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs_{meta_label}{EXT}"
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# PAIR-WISE MARGINALS (single cell, all possibles, and only one meta dataset at a time)


def plot_pairwise_marginals(
    df_dataset: pd.DataFrame,
    dataset_name: str,
    meta_label: str,
    outdir: Path,
    target: str = "TestRMSE",
) -> Path:
    """2D pairwise marginal heatmaps (fANOVA.plot_pairwise_marginal).

    For each HP pair (A, B) each cell (a, b) in the heatmap shows the median of
    *target* for all configurations with A=a and B=b, averaged over the third HP.
    The colour scale is shared across all three panels so relative magnitude is
    directly comparable.
    """
    import matplotlib.pyplot as plt

    # Pre-compute all three marginals so we can share the colour range.
    pivots = []
    for hp_x, hp_y in _HP_PAIRS:
        medians = (
            df_dataset.groupby([hp_x, hp_y])[target]
            .median()
            .reset_index()
        )
        piv = (
            medians.pivot(index=hp_y, columns=hp_x, values=target)
            .sort_index(ascending=True)
            .sort_index(axis=1, ascending=True)
        )
        pivots.append(piv)

    vmin = min(p.values.min() for p in pivots)
    vmax = max(p.values.max() for p in pivots)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"fANOVA pairwise marginals\n{meta_label}  /  {dataset_name}", fontsize=10
    )

    for ax, (hp_x, hp_y), piv in zip(axes, _HP_PAIRS, pivots):
        im = ax.imshow(
            np.log10(piv.values),
            aspect="auto",
            origin="lower",
            cmap="Blues",#"RdYlGn_r",
            vmin=np.log10(vmin),
            vmax=np.log10(vmax),
        )
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(r"\logTenRMSE", fontsize=8)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(
            [str(v) for v in piv.columns], rotation=45, ha="right", fontsize=7
        )
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([str(v) for v in piv.index], fontsize=7)
        ax.set_xlabel(_HP_DISPLAY[hp_x], fontsize=9)
        ax.set_ylabel(_HP_DISPLAY[hp_y], fontsize=9)
        ax.set_title(f"{hp_x} × {hp_y}", fontsize=9)

    plt.tight_layout()
    out = outdir / f"pairwise_marginals_{meta_label}_{_safe_fname(dataset_name)}{EXT}"
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_pairwise_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs(
    df_all: pd.DataFrame,
    meta_labels: list,
    dataset_names: list,
    outdir: Path,
    meta_labels_to_exclude: list,
    meta_labels_to_rename: dict,
    target: str = "TestRMSE",
):
    """Grid of pairwise marginal-effect plots, one row per meta-dataset, one column per regression dataset-HP pair. Each panel shows the median of *target* for all configurations with A=a and B=b, averaged over the third HP.
    The colour scale is shared across all panels so relative magnitude is directly comparable. 
    This plot is essentialy the plot_pairwise_marginals plots but all condensed into a single compact grid of subplots for easier comparison across meta-datasets and regression datasets. 
    The grid is organized such that each row corresponds to a different meta-dataset (main, validation, gplearn, gomea, etc.), and each column corresponds to a different regression dataset-HP pair (1191_BNG_pbc-TrainSize, 1191_BNG_pbc-PopulationSize, etc.). 
    This allows for easy visual comparison of the pairwise marginal effects across different meta-datasets and regression datasets.
    """
    import matplotlib.pyplot as plt

    # exlucde meta-datasets if specified
    if meta_labels_to_exclude:
        meta_labels = [label for label in meta_labels if label not in meta_labels_to_exclude]
        # also exclude from df_all
        df_all = df_all[~df_all["meta_dataset"].isin(meta_labels_to_exclude)]
    # rename meta-datasets if specified
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(label, label) for label in meta_labels]
        # also rename in df_all
        df_all["meta_dataset"] = df_all["meta_dataset"].map(meta_labels_to_rename).fillna(df_all["meta_dataset"])

    hp_names = HP_COLS

    fig, axes = plt.subplots(len(meta_labels), len(dataset_names) * len(hp_names), figsize=(len(dataset_names) * len(hp_names) * 4, len(meta_labels) * 4), sharey=False)

    # Pre-compute all three marginals for each dataset and each meta-dataset so we can share the colour range across all panels for each dataset and meta-dataset, so we have for each dataset a consistent colour scale across all meta-datasets and hyperparameter pairs.
    pivots_dict = {}
    for dataset_name in dataset_names:
        for meta_label in meta_labels:
            pivots = []
            for hp_x, hp_y in _HP_PAIRS:
                df_subset = df_all[(df_all["regression_dataset"] == dataset_name) & (df_all["meta_dataset"] == meta_label)]
                medians = (
                    df_subset.groupby([hp_x, hp_y])[target]
                    .median()
                    .reset_index()
                )
                piv = (
                    medians.pivot(index=hp_y, columns=hp_x, values=target)
                    .sort_index(ascending=True)
                    .sort_index(axis=1, ascending=True)
                )
                pivots.append(piv)
            pivots_dict[(dataset_name, meta_label)] = pivots

    # compute vmin and vmax for each dataset and meta-dataset across all meta-datasets and hyperparameter pairs
    vmin_vmax_dict = {}
    for (dataset_name, meta_label), pivots in pivots_dict.items():
        vmin = min(p.values.min() for p in pivots)
        vmax = max(p.values.max() for p in pivots)
        vmin_vmax_dict[(dataset_name, meta_label)] = (vmin, vmax)

    for i in range(len(meta_labels)):
        for j in range(len(dataset_names)):
            for k in range(len(_HP_PAIRS)):
                ax = axes[i, j * len(_HP_PAIRS) + k]
                meta_label = meta_labels[i]
                dataset_name = dataset_names[j]
                hp_x, hp_y = _HP_PAIRS[k]

                df_subset = df_all[(df_all["meta_dataset"] == meta_label) & (df_all["regression_dataset"] == dataset_name)]
                medians = (
                    df_subset.groupby([hp_x, hp_y])[target]
                    .median()
                    .reset_index()
                )
                piv = (
                    medians.pivot(index=hp_y, columns=hp_x, values=target)
                    .sort_index(ascending=True)
                    .sort_index(axis=1, ascending=True)
                )

                # Grid and ticks
                ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5, alpha=0.1)
                ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)

                im = ax.imshow(
                    np.log10(piv).values,
                    aspect="auto",
                    origin="lower",
                    cmap="Blues", #"RdYlGn_r",
                    vmin=np.log10(vmin_vmax_dict[(dataset_name, meta_label)][0]),
                    vmax=np.log10(vmin_vmax_dict[(dataset_name, meta_label)][1])
                )
                cbar = plt.colorbar(im, ax=ax)
                if j == 0 and k == 0:
                    ax.set_ylabel(r"\logTenRMSE", fontsize=12)
                ax.set_xlabel("")

                if i == 0:
                    ax.set_title(f"{DATASET_ALIASES[dataset_name]}    /    {_HP_DISPLAY[hp_x]} (x) × {_HP_DISPLAY[hp_y]} (y)", fontsize=9)
                if j == len(dataset_names) - 1 and k == len(_HP_PAIRS) - 1:
                    # put meta-label on the right side of the plot, put as label of cbar
                    cbar.set_label(meta_label.upper(), fontsize=10, rotation=270, labelpad=15)

                ax.set_xticks(range(len(piv.columns)))
                ax.set_xticklabels(
                    [str(v) for v in piv.columns], rotation=45, ha="right", fontsize=10
                )
                ax.set_yticks(range(len(piv.index)))
                ax.set_yticklabels([str(v) for v in piv.index], fontsize=10)

    plt.tight_layout()
    out = outdir / f"pairwise_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs{EXT}"
    plt.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_pairwise_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs_only_one_meta_label(
    df_all: pd.DataFrame,
    meta_label: str,
    dataset_names: list,
    outdir: Path,
    target: str = "TestRMSE",
):
    """
    This is same function as plot_pairwise_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs, absolutely identical, but it shows only one meta-dataset (meta-label), so in this case, we have that the rows are the regression datasets, and the column are the hyperparameters pairs.
    This is useful for comparing the pair-wise marginal effects across different regression datasets for a single meta-dataset in a more compact way.
    """
    import matplotlib.pyplot as plt

    hp_names = HP_COLS

    fig, axes = plt.subplots(len(dataset_names), len(hp_names), figsize=(len(hp_names) * 4, len(dataset_names) * 4), sharey=False)

    # Pre-compute all three marginals for each dataset and each meta-dataset so we can share the colour range across all panels for each dataset and meta-dataset, so we have for each dataset a consistent colour scale across all meta-datasets and hyperparameter pairs.
    pivots_dict = {}
    for dataset_name in dataset_names:
        pivots = []
        for hp_x, hp_y in _HP_PAIRS:
            df_subset = df_all[(df_all["regression_dataset"] == dataset_name) & (df_all["meta_dataset"] == meta_label)]
            medians = (
                df_subset.groupby([hp_x, hp_y])[target]
                .median()
                .reset_index()
            )
            piv = (
                medians.pivot(index=hp_y, columns=hp_x, values=target)
                .sort_index(ascending=True)
                .sort_index(axis=1, ascending=True)
            )
            pivots.append(piv)
        pivots_dict[(dataset_name, meta_label)] = pivots

    # compute vmin and vmax for each dataset and meta-dataset across all meta-datasets and hyperparameter pairs
    vmin_vmax_dict = {}
    for (dataset_name, meta_label), pivots in pivots_dict.items():
        vmin = min(p.values.min() for p in pivots)
        vmax = max(p.values.max() for p in pivots)
        vmin_vmax_dict[(dataset_name, meta_label)] = (vmin, vmax)


    for i in range(len(dataset_names)):
        for j in range(len(_HP_PAIRS)):
            ax = axes[i, j]
            dataset_name = dataset_names[i]
            hp_x, hp_y = _HP_PAIRS[j]

            df_subset = df_all[(df_all["meta_dataset"] == meta_label) & (df_all["regression_dataset"] == dataset_name)]
            medians = (
                df_subset.groupby([hp_x, hp_y])[target]
                .median()
                .reset_index()
            )
            piv = (
                medians.pivot(index=hp_y, columns=hp_x, values=target)
                .sort_index(ascending=True)
                .sort_index(axis=1, ascending=True)
            )

            # Grid and ticks
            ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5, alpha=0.1)
            ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)

            im = ax.imshow(
                np.log10(piv).values,
                aspect="auto",
                origin="lower",
                cmap="Blues", #"RdYlGn_r",
                vmin=np.log10(vmin_vmax_dict[(dataset_name, meta_label)][0]),
                vmax=np.log10(vmin_vmax_dict[(dataset_name, meta_label)][1])
            )

            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels(
                [str(v) for v in piv.columns], rotation=45, ha="right", fontsize=10
            )
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels([str(v) for v in piv.index], fontsize=10)

            if j == len(_HP_PAIRS) - 1:
                cbar = plt.colorbar(im, ax=ax)
            if i == 0:
                ax.set_title(r"\logTenRMSE", fontsize=12)
            #if j == 0:
            ax.set_ylabel(f"{_HP_DISPLAY[hp_y]}", fontsize=18)
            #else:
            #    ax.set_yticklabels([])
            #if i == len(dataset_names) - 1:
            ax.set_xlabel(f"{_HP_DISPLAY[hp_x]}", fontsize=18)
            #else:
            #    ax.set_xticklabels([])
            if j == len(_HP_PAIRS) - 1:
                cbar.set_label(f"{DATASET_ALIASES[dataset_name]}", fontsize=22, rotation=270, labelpad=20)

            #if j == len(_HP_PAIRS) - 1:
            #    cbar = plt.colorbar(im, ax=ax)
            #if i == 0:
            #    ax.set_title(f"{_HP_DISPLAY[hp_x]} (x) × {_HP_DISPLAY[hp_y]} (y)", fontsize=22)
            #if j == 0:
            #    ax.set_ylabel(r"Median " + r"\logTenRMSE", fontsize=18)
            #if i == len(dataset_names) - 1:
            #    ax.set_xlabel(f"{_HP_DISPLAY[hp_x]}", fontsize=18)
            #else:
            #    ax.set_xticklabels([])

            #if j == len(_HP_PAIRS) - 1:
            #    cbar.set_label(f"{DATASET_ALIASES[dataset_name]}", fontsize=18, rotation=270, labelpad=15)



    fig.suptitle(f"fANOVA pairwise marginals", fontsize=24)

    plt.tight_layout()
    out = outdir / f"pairwise_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs_{meta_label}{EXT}"
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out 

# IMPORTANCE BAR CHARTS (single cell, all possibles, and only one meta dataset at a time)

def plot_importance_barchart(
    shapley_df: pd.DataFrame,
    anova_df: pd.DataFrame,
    meta_label: str,
    dataset_name: str,
    outdir: Path,
) -> Path:
    """Importance bar chart for one (meta-dataset, regression dataset) pair.

    Left panel  — Shapley importance: fraction of total SS attributed to each HP
                  by the exact Shapley apportionment.
    Right panel — ANOVA SS breakdown: all seven terms (3 main effects, 3 pairwise
                  interactions, 1 triple interaction) as a horizontal bar chart,
                  colour-coded by order.  Main effects are blue, 2-way interactions
                  orange, the 3-way interaction purple.
    """
    import matplotlib.pyplot as plt

    shap_sub = shapley_df[shapley_df["regression_dataset"] == dataset_name].copy()
    anov_sub = (
        anova_df[anova_df["regression_dataset"] == dataset_name]
        .sort_values("importance", ascending=True)
        .copy()
    )

    fig, (ax_shap, ax_anov) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Hyperparameter importance\n{meta_label}  /  {dataset_name}", fontsize=10
    )

    # -- Left: Shapley ---------------------------------------------------------
    hp_colors = {"TrainSize": "#1AFF1A", "PopulationSize": "#4B0092", "Generations": "#5E6E14"}
    hps  = shap_sub["hyperparameter"].tolist()
    vals = shap_sub["shapley_importance"].tolist()
    bar_colors = [hp_colors.get(h, "#999") for h in hps]
    bars = ax_shap.bar(hps, vals, color=bar_colors)
    for bar, val in zip(bars, vals):
        ax_shap.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=8,
        )
    ax_shap.set_ylim(0, 1.1)
    ax_shap.set_ylabel("Shapley importance (fraction of total SS)")
    ax_shap.set_title("Shapley apportionment")
    ax_shap.grid(True, axis="y", alpha=0.3)

    # -- Right: all ANOVA terms -----------------------------------------------
    def _term_color(term: str) -> str:
        n_colon = term.count(":")
        if n_colon == 0:
            return "#1AFF1A"   # main effect – blue
        if n_colon == 1:
            return "#4B0092"   # 2-way – orange
        return "#5E6E14"       # 3-way – purple

    term_colors = [_term_color(t) for t in anov_sub["term"].tolist()]
    ax_anov.barh(
        anov_sub["term"], anov_sub["importance"],
        color=term_colors,
    )
    for i, (_, row) in enumerate(anov_sub.iterrows()):
        ax_anov.text(
            row["importance"] + 0.005, i,
            f"{row['importance']:.3f}",
            va="center", fontsize=8,
        )
    ax_anov.set_xlim(0, 1.1)
    ax_anov.set_xlabel("Fraction of total SS")
    ax_anov.set_title("ANOVA SS breakdown (all terms)")
    ax_anov.grid(True, axis="x", alpha=0.3)

    # Legend for colours
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#1AFF1A", label="Main effect"),
        Patch(facecolor="#4B0092", label="2-way interaction"),
        Patch(facecolor="#5E6E14", label="3-way interaction"),
    ]
    ax_anov.legend(handles=legend_elements, fontsize=7, loc="lower right")

    plt.tight_layout()
    out = outdir / f"importance_{meta_label}_{_safe_fname(dataset_name)}{EXT}"
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_importance_barchart_grid(
    anova_df_all: pd.DataFrame,
    meta_labels: list[str],
    dataset_names: list[str],
    title_suffix: str,
    outdir: Path,
    meta_labels_to_exclude: list[str],
    meta_labels_to_rename: dict[str, str],
) -> Path:
    """
    Very same plot of plot_importance_barchart, but condensed into a single grid of subplots for easier comparison across meta-datasets and regression datasets.
    In particular, only the anova breakdown is shown, as the shapley importance is already summarized in the previous plots.
    The rows are the meta-datasets, and the columns are the regression datasets. Each subplot shows the ANOVA SS breakdown for that (meta-dataset, regression dataset) pair.
    Importance bar chart for one (meta-dataset, regression dataset) pair.
    ANOVA SS breakdown (right panel of plot_importance_barchart): all seven terms (3 main effects, 3 pairwise interactions, 1 triple interaction) as a horizontal bar chart, colour-coded by order.  Main effects are blue, 2-way interactions orange, the 3-way interaction purple.
    """
    import matplotlib.pyplot as plt

    # exlucde meta-datasets if specified
    if meta_labels_to_exclude:
        meta_labels = [label for label in meta_labels if label not in meta_labels_to_exclude]
        # also exclude from df_all
        anova_df_all = anova_df_all[~anova_df_all["meta_dataset"].isin(meta_labels_to_exclude)]
    # rename meta-datasets if specified
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(label, label) for label in meta_labels]
        # also rename in df_all
        anova_df_all["meta_dataset"] = anova_df_all["meta_dataset"].map(meta_labels_to_rename).fillna(anova_df_all["meta_dataset"])

    fig, axes = plt.subplots(len(meta_labels), len(dataset_names), figsize=(len(dataset_names) * 6, len(meta_labels) * 4), sharey=False)

    # rename the HP_COLS to more readable names for the plot using HP_DISPLAY
    anova_df_all = anova_df_all.copy()
    anova_df_all["term"] = anova_df_all["term"].map(_HP_DISPLAY_PAIRS_ABBREVIATED)

    for i, meta_label in enumerate(meta_labels):
        for j, dataset_name in enumerate(dataset_names):
            ax = axes[i, j] if len(meta_labels) > 1 and len(dataset_names) > 1 else (axes[j] if len(meta_labels) == 1 else axes[i])
            anov_sub = (
                anova_df_all[(anova_df_all["meta_dataset"] == meta_label) & (anova_df_all["regression_dataset"] == dataset_name)]
                .sort_values("importance", ascending=True)
                .copy()
            )

            def _term_color(term: str) -> str:
                n_colon = term.count("×")
                if n_colon == 0:
                    return "#1AFF1A"   # main effect – blue
                if n_colon == 1:
                    return "#4B0092"   # 2-way – orange
                return "#5E6E14"       # 3-way – purple

            term_colors = [_term_color(t) for t in anov_sub["term"].tolist()]
            ax.barh(
                anov_sub["term"], anov_sub["importance"],
                color=term_colors,
            )
            for k, (_, row) in enumerate(anov_sub.iterrows()):
                ax.text(
                    row["importance"] + 0.005, k,
                    f"{row['importance']:.3f}",
                    va="center", fontsize=16, weight="bold"
                )

            # Grid and ticks
            ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5, alpha=0.1)
            ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)
            
            ax.set_xlim(0, 1.1)
            ax.set_xticks(np.arange(0, 1.2, 0.2))
            if i == len(meta_labels) - 1:
                ax.set_xlabel("Fraction of total Squared Sum (SS)", fontsize=20)
            else:
                ax.set_xlabel("")
                ax.set_xticklabels([])

            # increase fontsize of x-ticks
            ax.tick_params(axis='x', labelsize=16)
            # increase fontsize of y-ticks
            ax.tick_params(axis='y', labelsize=20)
            # increase fontsize of x-tick labels
            ax.set_xticklabels(ax.get_xticklabels(), fontsize=16)
            # increase fontsize of y-tick labels
            ax.set_yticklabels(ax.get_yticklabels(), fontsize=20)


            if i == 0:
                ax.set_title(f"{DATASET_ALIASES.get(dataset_name, dataset_name)}", fontsize=20)
            if j == len(dataset_names) - 1:
                ax.annotate(meta_label.upper(), xy=(1.05, 0.5), xycoords='axes fraction', fontsize=20, ha='left', va='center', rotation=270)

    # Legend for colours
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#1AFF1A", label="Main effect"),
        Patch(facecolor="#4B0092", label="2-way interaction"),
        Patch(facecolor="#5E6E14", label="3-way interaction"),
    ]


    plt.tight_layout()
    fig.legend(handles=legend_elements, fontsize=24, loc='upper center',
               bbox_to_anchor=(0.5, 0), ncol=3, bbox_transform=fig.transFigure)
    out = outdir / f"importance_barchart_grid{title_suffix}{EXT}"
    plt.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return out


def plot_importance_barchart_grid_only_one_meta_label(
    shap_df: pd.DataFrame,
    shap_values_dict_interactions: pd.DataFrame,
    plot_also_shapley_interactions: bool,
    anova_df_all: pd.DataFrame,
    meta_label: str,
    dataset_names: list[str],
    outdir: Path,
) -> Path:
    """
    Very same plot of plot_importance_barchart_grid, but it shows only one meta-dataset (meta-label) in a single rows, with the three datasets as columns, and each plot with the ANOVA SS breakdown for that (meta-dataset, regression dataset) pair.
    Optionally, if plot_also_shapley_interactions is True, it will also plot the Shapley importance for the interactions, in the second row, with the same layout as the ANOVA SS breakdown, so that we can compare the Shapley importance and the ANOVA SS breakdown for the interactions.
    Note that the triple interaction is not included in the Shapley importance, as it is not possible to compute it with the current implementation of the Shapley values.
    shap_values_dict_interactions and anova_df_all share the same structure as pandas DataFrames, with the columns: meta_dataset, regression_dataset, term, importance. The term column contains the hyperparameter names and their interactions, and the importance column contains the corresponding importance values.
    Importance bar chart for one (meta-dataset, regression dataset) pair.
    ANOVA SS breakdown (right panel of plot_importance_barchart): all seven terms (3 main effects, 3 pairwise interactions, 1 triple interaction) as a horizontal bar chart, colour-coded by order.  Main effects are blue, 2-way interactions orange, the 3-way interaction purple.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3 if plot_also_shapley_interactions else 2, len(dataset_names), figsize=(len(dataset_names) * 5, (3 if plot_also_shapley_interactions else 2) * 4), sharey=False, squeeze=False)

    # rename the HP_COLS to more readable names for the plot using HP_DISPLAY
    anova_df_all = anova_df_all.copy()
    anova_df_all["term"] = anova_df_all["term"].map(_HP_DISPLAY_PAIRS)

    shap_values_dict_interactions = shap_values_dict_interactions.copy()
    shap_values_dict_interactions["term"] = shap_values_dict_interactions["term"].map(_HP_DISPLAY_PAIRS)

    # put absolute value on importance of shap_values_dict_interactions, as it can be negative, but we want to show the magnitude of the importance
    shap_values_dict_interactions["importance"] = shap_values_dict_interactions["importance"].abs()

    shap_df_all = shap_df.copy()
    shap_df_all["meta_dataset"] = meta_label
    # rename hyperparameter column to term and shapley_importance column to importance to match anova_df_all and shap_values_dict_interactions
    shap_df_all = shap_df_all.rename(columns={"hyperparameter": "term", "shapley_importance": "importance"})
    shap_df_all["term"] = shap_df_all["term"].map(_HP_DISPLAY_PAIRS)

    importance_list = [anova_df_all]
    if plot_also_shapley_interactions:
        importance_list.append(shap_values_dict_interactions)
    importance_list.append(shap_df_all)

    #ax_shap.set_ylabel("Shapley importance (fraction of total SS)")
    #ax_shap.set_title("Shapley apportionment")
    
    for i, importance_df in enumerate(importance_list, 0):
        for j, dataset_name in enumerate(dataset_names):
            ax = axes[i, j]
            anov_sub = (
                importance_df[(importance_df["meta_dataset"] == meta_label) & (importance_df["regression_dataset"] == dataset_name)]
                .sort_values("importance", ascending=True)
                .copy()
            )

            def _term_color(term: str) -> str:
                n_colon = term.count("×")
                if n_colon == 0:
                    return "#1AFF1A"   # main effect – blue
                if n_colon == 1:
                    return "#4B0092"   # 2-way – orange
                return "#5E6E14"       # 3-way – purple

            term_colors = [_term_color(t) for t in anov_sub["term"].tolist()]
            ax.barh(
                anov_sub["term"], anov_sub["importance"],
                color=term_colors,
            )
            for k, (_, row) in enumerate(anov_sub.iterrows()):
                ax.text(
                    row["importance"] + 0.005, k,
                    f"{row['importance']:.3f}",
                    va="center", fontsize=8,
                )

            # Grid and ticks
            ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5, alpha=0.1)
            ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)
            
            if i == 0:
                ax.set_xlim(0, 1.1)
                ax.set_xticks(np.arange(0, 1.2, 0.2))
                ax.set_xlabel("ANOVA importance (fraction of total squared sum)", fontsize=15)
            elif i == 1 and len(importance_list) > 2:
                ax.set_xlim(0, 0.1)
                ax.set_xticks(np.arange(0, 0.1, 0.02))
                ax.set_xlabel("Median absolute Shapley interaction value", fontsize=15)
            elif i == 2 or i == 1 and len(importance_list) == 2:
                ax.set_xlim(0, 1.1)
                ax.set_xticks(np.arange(0, 1.2, 0.2))
                ax.set_xlabel("Shapley importance (fraction of total squared sum)", fontsize=15)

            if i == 0:
                ax.set_title(f"{DATASET_ALIASES.get(dataset_name, dataset_name)}", fontsize=22)
            if j == len(dataset_names) - 1:
                ax.annotate('ANOVA' if i == 0 else ('SHAPLEY (PAIRS)' if i == 1 and len(importance_list) > 2 else 'SHAPLEY (EXACT)'), xy=(1.05, 0.5), xycoords='axes fraction', fontsize=20, ha='left', va='center', rotation=270)

    # Legend for colours
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#1AFF1A", label="Main effect"),
        Patch(facecolor="#4B0092", label="2-way interaction"),
        Patch(facecolor="#5E6E14", label="3-way interaction"),
    ]

    plt.tight_layout()
    fig.legend(handles=legend_elements, fontsize=12, loc='upper center',
               bbox_to_anchor=(0.5, 0), ncol=3, bbox_transform=fig.transFigure)
    out = outdir / f"importance_barchart_grid_{meta_label}{"_with_shap_pairs" if plot_also_shapley_interactions else ''}{EXT}"
    plt.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return out


def plot_hierarchical_similarity_barchart_grid(
    anova_df_all: pd.DataFrame,
    meta_labels: list[str],
    dataset_names: list[str],
    outdir: Path,
    meta_labels_to_exclude: list[str],
    meta_labels_to_rename: dict[str, str],
) -> Path:
    """
    Here, we retrieve for each meta_dataset and each regression dataset, the vector representing the importance of the hyperparameters and their interactions, always in the same order (TrainSize, PopulationSize, Generations, TrainSize×PopulationSize, TrainSize×Generations, PopulationSize×Generations, TrainSize×PopulationSize×Generations),
    then, we store these vectors and we create additional vectors for each meta_dataset, which are the average of the vectors of the regression datasets belonging to that meta_dataset. This way, for each meta_dataset, we have four vectors: one for each regression dataset, and one for the average of the regression datasets.
    Then, we plot basically a 2x2 plots where each subplot is a heatmap, the upper left heatmap is the heatmap related to the average vectors, while the other three heatmaps are the heatmaps related to the regression datasets.
    The heatmaps show the similarity between the vectors of the meta_datasets, where the similarity is computed as the cosine similarity between the vectors. A shared colorbar is depicted at the bottom of the plot, then on top of each heatmap, a hierarchical clustering is performed to group the meta_datasets based on their similarity, and the dendrogram is shown on top of each heatmap.
    The meta_datasets are ordered according to the hierarchical clustering, so that similar meta_datasets are close to each other in the heatmap. 
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    from scipy.cluster import hierarchy
    from scipy.spatial.distance import squareform

    # Filter and rename
    if meta_labels_to_exclude:
        meta_labels = [l for l in meta_labels if l not in meta_labels_to_exclude]
        anova_df_all = anova_df_all[~anova_df_all["meta_dataset"].isin(meta_labels_to_exclude)]
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(l, l) for l in meta_labels]
        anova_df_all = anova_df_all.copy()
        anova_df_all["meta_dataset"] = (
            anova_df_all["meta_dataset"].map(meta_labels_to_rename)
            .fillna(anova_df_all["meta_dataset"])
        )

    terms_order = [
        "TrainSize", "PopulationSize", "Generations",
        "TrainSize:PopulationSize", "TrainSize:Generations",
        "PopulationSize:Generations", "TrainSize:PopulationSize:Generations",
    ]

    def get_vec_df(reg_dataset: str) -> pd.DataFrame:
        """Return (n_meta × n_terms) DataFrame of importances for this dataset."""
        sub = anova_df_all[anova_df_all["regression_dataset"] == reg_dataset]
        piv = sub.pivot_table(index="meta_dataset", columns="term", values="importance")
        return piv.reindex(index=meta_labels, columns=terms_order, fill_value=0.0)

    dataset_vecs = {ds: get_vec_df(ds) for ds in dataset_names}
    avg_vecs = sum(dataset_vecs[ds] for ds in dataset_names) / len(dataset_names)

    # build a dataframe where we have as first column the regression dataset, as a second column the meta_dataset, and then as the next 7 columns the corresponding importance values for the 7 terms, in the same order as terms_order.
    importance_df = pd.DataFrame()

    for ds in dataset_names:
        vec_df = dataset_vecs[ds]
        for meta in meta_labels:
            row = {"regression_dataset": ds, "meta_dataset": meta}
            row.update({term: vec_df.loc[meta, term] for term in terms_order})
            importance_df = pd.concat([importance_df, pd.DataFrame([row])], ignore_index=True)

    importance_df = importance_df.astype({"regression_dataset": str, "meta_dataset": str, **{term: float for term in terms_order}})
    importance_df.to_csv(outdir / "anova_importance_vectors.csv", index=False)

    # panels: (title, vec_df)
    panels = [("Average", avg_vecs)] + [
        (DATASET_ALIASES.get(ds, ds), dataset_vecs[ds]) for ds in dataset_names
    ]

    for title, vec_df in panels:
        if not np.all(vec_df.values >= 0):
            raise ValueError(f"Negative importance values found in {title} panel.")
        #print(f"{title} panel: {vec_df.shape[0]} meta-datasets × {vec_df.shape[1]} terms")
        #print(vec_df)

    def cosine_sim_matrix(df: pd.DataFrame) -> np.ndarray:
        vals = df.values.astype(float)
        norms = np.linalg.norm(vals, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normed = vals / norms
        return normed @ normed.T  # all values in [0,1] since importances ≥ 0

    # Figure: 2×2 outer grid, each cell = small dendrogram row + heatmap row
    n_m = len(meta_labels)
    panel_w = max(3.5, n_m * 0.55 + 1.5)
    panel_h = 4.5
    fig = plt.figure(figsize=(2 * panel_w, 2 * panel_h), layout="constrained")
    outer_gs = GridSpec(2, 2, figure=fig, hspace=0.20, wspace=0.30)

    sm = plt.cm.ScalarMappable(cmap="Blues", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])

    for idx, (title, vec_df) in enumerate(panels):
        pr, pc = divmod(idx, 2)
        inner_gs = GridSpecFromSubplotSpec(
            2, 1,
            subplot_spec=outer_gs[pr, pc],
            height_ratios=[0.22, 0.78],
            hspace=0.0,
        )
        ax_dend = fig.add_subplot(inner_gs[0])
        ax_heat = fig.add_subplot(inner_gs[1])

        sim = cosine_sim_matrix(vec_df)
        dist = np.clip(1.0 - sim, 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        condensed = squareform(dist, checks=False)
        linkage = hierarchy.linkage(condensed, method="average")
        order = hierarchy.leaves_list(linkage)

        # Rescale linkage heights to give lower clusters more vertical visibility
        # Using square root scaling expands small distances near the bottom
        linkage_scaled = linkage.copy()
        linkage_scaled[:, 2] = np.sqrt(linkage_scaled[:, 2])

        ordered_labels = [meta_labels[o] for o in order]
        sim_ord = sim[np.ix_(order, order)]

        # Dendrogram
        hierarchy.dendrogram(
            linkage_scaled,
            ax=ax_dend,
            orientation="top",
            no_labels=True,
            color_threshold=0,
            link_color_func=lambda _: "black",
        )
        ax_dend.set_axis_off()
        #ax_dend.set_title(title, fontsize=10, pad=3)
        ax_heat.annotate(title, xy=(1.05, 0.5), xycoords='axes fraction', fontsize=20, ha='left', va='center', rotation=270)

        # Heatmap
        ax_heat.imshow(sim_ord, aspect="auto", cmap="Blues",
                       vmin=0.0, vmax=1.0, interpolation="nearest")
        ax_heat.set_xticks(range(n_m))
        ax_heat.set_xticklabels([l.upper() for l in ordered_labels],
                                rotation=45, ha="right", fontsize=7)
        ax_heat.set_yticks(range(n_m))
        ax_heat.set_yticklabels([l.upper() for l in ordered_labels], fontsize=7)
        ax_heat.tick_params(bottom=False, top=False, left=False, right=False)

        for r in range(n_m):
            for c in range(n_m):
                v = sim_ord[r, c]
                ax_heat.text(c, r, f"{v:.2f}",
                             ha="center", va="center", fontsize=12,
                             color="white" if v > 0.65 else "black")

    # Shared horizontal colorbar below everything
    plt.tight_layout()
    cbar_ax = fig.add_axes([0.15, 0.02, 0.7, 0.018])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Cosine similarity", fontsize=12, labelpad=3)
    cbar.ax.tick_params(labelsize=8)

    out = outdir / f"hierarchical_similarity_barchart_grid{EXT}"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_importance_summary(
    shapley_all: pd.DataFrame,
    meta_label: str,
    outdir: Path,
) -> Path:
    """Grouped bar chart of Shapley importance across all regression datasets
    within one meta-dataset — one group per dataset, one bar per HP.
    """
    import matplotlib.pyplot as plt

    pivot = shapley_all.pivot_table(
        index="regression_dataset",
        columns="hyperparameter",
        values="shapley_importance",
    )
    pivot = pivot[[hp for hp in HP_COLS if hp in pivot.columns]]

    n_ds  = len(pivot)
    n_hps = len(pivot.columns)
    x = np.arange(n_ds)
    width = 0.8 / n_hps
    colors = ["#1AFF1A", "#4B0092", "#5E6E14"]

    fig, ax = plt.subplots(figsize=(max(8, n_ds * 1.8), 5))
    for i, hp in enumerate(pivot.columns):
        ax.bar(
            x + i * width,
            pivot[hp].values,
            width=width,
            label=hp,
            color=colors[i % len(colors)],
            alpha=0.85,
        )

    ax.set_xticks(x + width * (n_hps - 1) / 2)
    ax.set_xticklabels(pivot.index.tolist(), rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Shapley importance")
    ax.set_title(f"Shapley importance by dataset — {meta_label}")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out = outdir / f"importance_summary_{meta_label}{EXT}"
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out

# CROSS HEATMAP


def plot_cross_meta_heatmap(
    pivot: pd.DataFrame,
    title_suffix: str,
    outdir: Path,
    meta_labels: List[str],
    meta_labels_to_exclude: List[str] = None,
    meta_labels_to_rename: Dict[str, str] = None
) -> Path:
    """Heatmap of Shapley importance with rows = (dataset, HP) and columns =
    meta-dataset — the cross-run comparison analogous to fANOVA's multi-run view.
    Cell values are annotated; rows are sorted to group HPs together.
    """
    import matplotlib.pyplot as plt

    sorted_pivot = pivot.copy()

    # exclude meta_labels_to_exclude if provided
    if meta_labels_to_exclude:
        meta_labels = [label for label in meta_labels if label not in meta_labels_to_exclude]
    # rename columns if provided
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(label, label) for label in meta_labels]

    # exclude meta_labels_to_exclude if provided
    if meta_labels_to_exclude:
        sorted_pivot = sorted_pivot.drop(columns=meta_labels_to_exclude, errors='ignore')
    # rename columns if provided
    if meta_labels_to_rename:
        sorted_pivot.columns = [meta_labels_to_rename.get(c, c) for c in sorted_pivot.columns]

    # sort columns by meta_labels order
    sorted_pivot = sorted_pivot[meta_labels]
    sorted_pivot.columns = [c.upper() for c in sorted_pivot.columns]

    # Sort rows so all three datasets are adjacent for each hyperparameter.
    sorted_pivot = sorted_pivot.sort_index(level=["regression_dataset", "hyperparameter"], ascending=[False, True])

    n_rows = len(sorted_pivot)
    n_cols = len(sorted_pivot.columns)

    fig, ax = plt.subplots(figsize=(max(8, n_cols * 1.4), max(4, n_rows * 0.45 + 1.5)))
    im = ax.imshow(
        sorted_pivot.values.astype(float),
        aspect="auto",
        cmap="Blues", #"RdYlGn_r",
        vmin=0, vmax=1,
    )
    cbar = plt.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label("Shapley importance", fontsize=10, rotation=270, labelpad=15)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(sorted_pivot.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(n_rows))
    row_labels = [f"{DATASET_ALIASES.get(ds, ds)}  ·  {_HP_DISPLAY.get(hp, hp)}" for ds, hp in sorted_pivot.index.tolist()]
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_title("Shapley importance across meta-datasets", fontsize=11)

    for i in range(n_rows):
        for j in range(n_cols):
            val = sorted_pivot.values[i, j]
            if not np.isnan(val):
                text_color = "black" # "white" if (val < 0.15 or val > 0.85) else "black"
                # put the text in the center of the cell and in bold
                ax.text(
                    j, i, f"{val:.2f}",
                    ha="center", va="center", fontsize=22, color=text_color, fontweight="bold"
                )

    plt.tight_layout()
    out = outdir / ("cross_meta_importance_heatmap" + title_suffix + EXT)
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# SPEARMAN RANK CORRELATION HEATMAP AMONG META-DATASETS


def prepare_dataset_prior_to_spearmans_rank_correlation(data: pd.DataFrame):
    datasets = data['Dataset'].unique()
    norm_params = {}
    
    for dataset in datasets:
        dataset_train = data[data['Dataset'] == dataset]
        
        dataset_train_log = dataset_train.copy()
        dataset_train_log['TestRMSE'] = np.log10(dataset_train_log['TestRMSE'])
        valid_values = dataset_train_log['TestRMSE']

        max_value = valid_values.max()
        percentile_1 = np.percentile(valid_values, 80)  # 80th percentile
        norm_params[dataset] = {'max': max_value, 'p1': percentile_1}
    
    def normalize_df(df, params):
        df = df.copy()
        for dataset in df['Dataset'].unique():
            mask = df['Dataset'] == dataset
            p = params[dataset]

            df.loc[mask, 'TestRMSE'] = np.log10(df.loc[mask, 'TestRMSE'])
            df.loc[mask, 'TestRMSE'] = df.loc[mask, 'TestRMSE'] / p['max']
        return df
    
    train_data = normalize_df(data, norm_params)    
    return train_data


def compute_spearman_rank_correlation_heatmap_among_meta_datasets(
    meta_datasets: Dict[str, pd.DataFrame],
    use_extra_reg_datasets: bool,
    outdir: Path,
    meta_labels_to_exclude: List[str] = None,
    meta_labels_to_rename: Dict[str, str] = None
) -> Path:
    """
    Compute the Spearman rank correlation heatmap among meta-datasets based on their TestRMSE performance. Each key in the dictionary is a metadataset. Each metadaset is Dataset,TrainSize,PopulationSize,Generations,TestRMSE.
    The function computes the Spearman rank correlation between the TestRMSE values of each pair of meta-datasets and plots a heatmap of the correlation matrix.
    First of all, we need to merge the meta-datasets on the hyperparameters (TrainSize, PopulationSize, Generations) and the regression dataset (Dataset), so that we have a common set of rows for each pair of meta-datasets.
    Then we compute the Spearman rank correlation between the TestRMSE values of each pair of meta-datasets.
    After, we plot the heatmap of the correlation matrix, with the meta-dataset labels on the axes and the correlation values annotated in each cell.
    The output is a heatmap saved as a file in the specified output directory.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    if meta_labels_to_exclude is not None:
        meta_datasets = {k: v for k, v in meta_datasets.items() if k not in meta_labels_to_exclude}
    if meta_labels_to_rename is not None:
        meta_datasets = {meta_labels_to_rename.get(k, k): v for k, v in meta_datasets.items()}

    meta_labels = list(meta_datasets.keys())
    n_meta = len(meta_labels)

    # Create a DataFrame to hold the TestRMSE values for each meta-dataset
    test_rmse_df = pd.DataFrame()

    for label, df in meta_datasets.items():
        # We need to merge on the hyperparameters and the regression dataset
        df_subset = df[['Dataset', 'TrainSize', 'PopulationSize', 'Generations', 'TestRMSE']].copy()
        if not use_extra_reg_datasets:
            # filter df_subset only for the MAIN_DATASETS
            df_subset = df_subset[df_subset['Dataset'].isin(MAIN_DATASETS)]
        else:
            # filter df_subset only for the EXTRA_DATASETS
            df_subset = df_subset[df_subset['Dataset'].isin(EXTRA_DATASETS)]
        df_subset = prepare_dataset_prior_to_spearmans_rank_correlation(df_subset)
        # group by the three hyperparameters ONLY, and take the median of TestRMSE across BOTH regression datasets and repetitions, so that we have a single TestRMSE value for each combination of hyperparameters
        df_subset = df_subset.groupby(['TrainSize', 'PopulationSize', 'Generations'], as_index=False)['TestRMSE'].median()
        df_subset['meta_dataset'] = label.upper()
        test_rmse_df = pd.concat([test_rmse_df, df_subset], ignore_index=True)

    # Pivot the DataFrame to have meta-datasets as columns and (TrainSize, PopulationSize, Generations) as index
    pivot_df = test_rmse_df.pivot_table(
        index=['TrainSize', 'PopulationSize', 'Generations'],
        columns='meta_dataset',
        values='TestRMSE'
    )

    meta_labels = [label.upper() for label in meta_labels]

    # Compute the Spearman rank correlation matrix
    corr_matrix, _ = spearmanr(pivot_df.fillna(0), axis=0)
    corr_matrix = pd.DataFrame(corr_matrix, index=meta_labels, columns=meta_labels)

    # Plot the heatmap
    fig, ax = plt.subplots(figsize=(max(8, n_meta * 1.5), max(6, n_meta * 1.5)))
    im = ax.imshow(corr_matrix.values, cmap='Blues', vmin=-1, vmax=1)
    # reduce colorbar height to 0.5 of the original size
    cbar = plt.colorbar(im, ax=ax, shrink=0.5)
    cbar.set_label('Spearman Rank Correlation', fontsize=10, rotation=270, labelpad=15)

    ax.set_xticks(range(n_meta))
    ax.set_xticklabels(meta_labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(n_meta))
    ax.set_yticklabels(meta_labels, fontsize=10)
    ax.set_title('Spearman Rank Correlation Heatmap Among Meta-Datasets', fontsize=12)

    for i in range(n_meta):
        for j in range(n_meta):
            val = corr_matrix.values[i, j]
            text_color = "black" if val < 0.5 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=24, color=text_color, fontweight="bold")

    plt.tight_layout()
    out = outdir / ("spearman_rank_correlation_performance_heatmap_among_meta_datasets" + ("_extra_reg_data" if use_extra_reg_datasets else "") + EXT)
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# PERFORMANCE OF GP SYSTEMS

def check_gp_systems_performance_to_boxplot(
        meta_datasets: Dict[str, pd.DataFrame],
        meta_labels: list[str],
        dataset_names: list[str],
        train_size: int,
        pop_size: int,
        num_generations: int,
        outdir: Path,
        meta_labels_to_exclude: List[str],
        meta_labels_to_rename: dict[str, str]
    ) -> None:

    """
    This function checks the performance of GP systems by generating boxplots for each meta-dataset and regression dataset combination.
    It filters the meta-datasets based on the specified hyperparameters (train_size, pop_size, num_generations) and creates boxplots of the TestRMSE values.
    The boxplots are saved in the specified output directory.
    The structure is a subplots with one column and one row per regression dataset, and each subplot contains boxplots of different colours, one box for each GP system/meta-dataset, where each box accounts for the repetitions (not aggreageted) of the TestRMSE values for that (meta-dataset, regression dataset) pair and the specified hyperparameters.
    Other than that, Mann-Whitney U test is performed, for each regression dataset, to check for each GP system if it outperforms at least one other GP system in the same regression dataset, so all pairs are compared. Then, a Holm-Bonferroni correction is applied to the p-values of the Mann-Whitney U tests to check eventually the best overall method for each regression dataset.
    We highlight the GP systems that outperform at least one other GP system in the same regression dataset with a asterisk on top, and we also highlight the best overall GP system for each regression dataset with a dagger.
    To do statistical tests, use perform_mannwhitneyu_holm_bonferroni function from stat_test.py.
    """

    import matplotlib.pyplot as plt
    import seaborn as sns

    # exlucde meta-datasets if specified
    if meta_labels_to_exclude:
        meta_labels = [label for label in meta_labels if label not in meta_labels_to_exclude]
        # also exclude from meta_datasets
        meta_datasets = {k: v for k, v in meta_datasets.items() if k not in meta_labels_to_exclude}
        
    # rename meta-datasets if specified
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(label, label) for label in meta_labels]
        # also rename in meta_datasets
        meta_datasets = {meta_labels_to_rename.get(k, k): v for k, v in meta_datasets.items()}


    # For each regression dataset, build two dictionaries: one when the key is the regression dataset, then the value is another dictionary where the key is the metadataset and the value is a list of TestRMSE values for that (meta-dataset, regression dataset) pair and the specified hyperparameters, and another dictionary where the key is the regression dataset, then the value is another dictionary where the key is the metadataset and the value is a tuple of boolean stating (to_be_marked_with_asterisk, to_be_marked_with_dagger), where to_be_marked_with_asterisk and to_be_marked_with_dagger are boolean values indicating whether the GP system should be marked with an asterisk or a dagger, respectively, based on the outcome of the statistical tests as described in the doc-string of this method.
    values_dict = {}
    stats_dict = {}
    for dataset_name in dataset_names:
        values_dict[dataset_name] = {}
        stats_dict[dataset_name] = {}
        for meta_label in meta_labels:
            df = meta_datasets[meta_label]
            # filter df for the specified hyperparameters and regression dataset
            df_filtered = df[
                (df["Dataset"] == dataset_name) &
                (df["TrainSize"] == train_size) &
                (df["PopulationSize"] == pop_size) &
                (df["Generations"] == num_generations)
            ]
            values_dict[dataset_name][meta_label] = np.log10(df_filtered["TestRMSE"].tolist()).tolist()

        # perform statistical tests for this regression dataset
        holm_dict, mann_dict = perform_mannwhitneyu_holm_bonferroni(values_dict[dataset_name], alternative='less', alpha=0.05)
        for meta_label in meta_labels:
            to_be_marked_with_asterisk = any(mann_dict[meta_label][meta_label_2] for meta_label_2 in mann_dict[meta_label])
            to_be_marked_with_dagger = holm_dict[meta_label]
            stats_dict[dataset_name][meta_label] = (to_be_marked_with_asterisk, to_be_marked_with_dagger)

    # For each regression dataset, build a dictionary where the key is the regression dataset, and the value is a DataFrame with columns "GP System" and "RMSE", where "GP System" is the meta-dataset and "RMSE" is the TestRMSE values for that (meta-dataset, regression dataset) pair and the specified hyperparameters.
    df_dict = {}
    for dataset_name in dataset_names:
        df_dict[dataset_name] = pd.DataFrame({
            "GP System": [meta_label for meta_label in meta_labels for _ in range(len(values_dict[dataset_name][meta_label]))],
            "RMSE": [rmse for meta_label in meta_labels for rmse in values_dict[dataset_name][meta_label]]
        })


    # DRAW THE PLOT

    n_ds = len(dataset_names)
    fig, axes = plt.subplots(nrows=n_ds, ncols=1, figsize=(max(8, n_ds * 1.8), max(4, n_ds * 2.5)), layout='constrained')
    if n_ds == 1:
        axes = [axes]

    for i, dataset_name in enumerate(dataset_names):
        df = df_dict[dataset_name]
        ax = axes[i]
        # Grid and ticks
        ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5, alpha=0.1)
        ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)
        #use seaborn boxplot with palette
        ggg = sns.boxplot(x="GP System", y="RMSE", data=df, ax=ax, palette="Set2", showfliers=False, order=meta_labels)
        
        ax.annotate(f"{DATASET_ALIASES.get(dataset_name, dataset_name)}", xy=(1.0, 0.5), xycoords='axes fraction', fontsize=18, ha='left', va='center', rotation=270)
        ax.set_ylabel(r'$\log_{10}(\text{RMSE})$', fontsize=18, labelpad=10) #labelpad=22 if i == 0 else (2 if i == 1 else 5))

        if i == len(dataset_names) - 1:
            ax.set_xlabel("GP System", fontsize=18)
            # set xlabel tickvalues to uppercase
            ax.set_xticklabels([label.upper() for label in meta_labels], fontsize=8, rotation=30, ha="right")
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])

        # Add asterisks and daggers based on statistical tests, fix based on seaborn plot
        for j, meta_label in enumerate(meta_labels):
            to_be_marked_with_asterisk, to_be_marked_with_dagger = stats_dict[dataset_name][meta_label]
            # put under the box at the bottom of the boxplot
            y_pos = {'1595_poker': 0.7, '1191_BNG_pbc': 0, '1196_BNG_pharynx': 0}.get(dataset_name)
            #if to_be_marked_with_asterisk:
            #    ax.text(j, y_pos, "*", ha='center', va='bottom', fontsize=14, color='black')
            #if to_be_marked_with_dagger:
            #    ax.text(j, y_pos, "†", ha='center', va='bottom', fontsize=14, color='black')

    plt.tight_layout()
    out = outdir / f"gp_systems_performance_boxplot_train{train_size}_pop{pop_size}_gen{num_generations}{EXT}"
    plt.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return out
        
    

def check_single_hyperparameter_value_performance_to_boxplot(
        meta_datasets: Dict[str, pd.DataFrame],
        meta_labels: list[str],
        dataset_names: list[str],
        hp_values: list[int],
        palette_meta_datasets: dict[str, str],
        outdir: Path,
        meta_labels_to_exclude: List[str],
        meta_labels_to_rename: dict[str, str]
    ) -> None:

    """
    This function checks the impact of the single hyperparameter values for the specified GP systems on the provided regression datasets by generating boxplots for each hyperparameter value, meta-dataset, and regression dataset combination.
    In particular, we have three columns for the three hyperparameters (train_size, pop_size, num_generations) and one row per regression dataset. Each subplot is therefore a collection of boxplots, on the x-axis we have the different values
    for the given hyperparameter for that column, and for each x value we have several boxes, one for each GP system/meta-dataset, the y is the TestRMSE, and the values within each box are all the TestRMSE values for that (meta-dataset, regression dataset) pair obtained by all the runs where the hyperpamater value of that column is set to the x value.
    The boxplots are saved in the specified output directory.
    """

    import matplotlib.pyplot as plt
    import seaborn as sns

    # exlucde meta-datasets if specified
    if meta_labels_to_exclude:
        meta_labels = [label for label in meta_labels if label not in meta_labels_to_exclude]
        # also exclude from meta_datasets
        meta_datasets = {k: v for k, v in meta_datasets.items() if k not in meta_labels_to_exclude}
        
    # rename meta-datasets if specified
    if meta_labels_to_rename:
        meta_labels = [meta_labels_to_rename.get(label, label) for label in meta_labels]
        # also rename in meta_datasets
        meta_datasets = {meta_labels_to_rename.get(k, k): v for k, v in meta_datasets.items()}

    all_values = {(hp, dataset): {hp: [], "RMSE": [], "GP System": []} for hp in HP_COLS for dataset in dataset_names}
    for hp in HP_COLS:
        for dataset in dataset_names:
            for meta_label in meta_labels:
                df = meta_datasets[meta_label]
                # filter df for the specified regression dataset
                df_filtered = df[(df["Dataset"] == dataset)]
                # group the df_filtered by the provided hp
                df_grouped = df_filtered.groupby(hp)
                for hp_val in hp_values:
                    # filter the grouped dataframe by the hp_val for hp and get the list of TestRMSE
                    test_rmse_list = np.log10(df_grouped.get_group(hp_val)["TestRMSE"].tolist())
                    all_values[(hp, dataset)][hp].extend([hp_val] * len(test_rmse_list))
                    all_values[(hp, dataset)]["RMSE"].extend(test_rmse_list)
                    all_values[(hp, dataset)]["GP System"].extend([meta_label] * len(test_rmse_list))

    # DRAW THE PLOT

    n, m = len(dataset_names), len(HP_COLS)
    fig, axes = plt.subplots(nrows=n, ncols=m, figsize=(m * 3, n * 3), layout='constrained', squeeze=False)

    for i, dataset_name in enumerate(dataset_names):
        for j, hp in enumerate(HP_COLS):
            df = pd.DataFrame(all_values[(hp, dataset_name)])
            ax = axes[i][j]
            # Grid and ticks
            ax.grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5, alpha=0.1)
            ax.tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)
            #use seaborn boxplot with palette
            ggg = sns.boxplot(x=hp, y="RMSE", hue="GP System", data=df, ax=ax, palette=palette_meta_datasets, showfliers=False, hue_order=meta_labels, legend=False)

            if i == len(dataset_names) - 1:
                ax.set_xlabel(HP_COLS_ALIASES.get(hp, hp), fontsize=18)
            else:
                ax.set_xlabel("")
                ax.set_xticklabels([])

            if j == 0:
                ax.set_ylabel(r'$\log_{10}(\text{RMSE})$', fontsize=18, labelpad=10)
            else:
                ax.set_ylabel("")

            if j == len(HP_COLS) - 1:
                ax.annotate(f"{DATASET_ALIASES.get(dataset_name, dataset_name)}", xy=(1.0, 0.5), xycoords='axes fraction', fontsize=18, ha='left', va='center', rotation=270)


    # Legend for colours
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=palette_meta_datasets[palette], label=palette.upper()) for palette in palette_meta_datasets]

    plt.tight_layout()
    fig.legend(handles=legend_elements, fontsize=12, loc='upper center',
               bbox_to_anchor=(0.5, 0), ncol=3, bbox_transform=fig.transFigure)
    

    out = outdir / f"gp_hyperparam_values_grouped_performance{EXT}"
    plt.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return out


# FANOVA PLOTS

def generate_fanova_plots(
    meta_datasets: Dict[str, pd.DataFrame],
    anova_results: Dict[str, pd.DataFrame],
    shapley_results: Dict[str, pd.DataFrame],
    pivot: pd.DataFrame,
    pivot_extra_reg_data: pd.DataFrame,
    outdir: Path,
) -> None:
    """Generate all fANOVA-style plots and save them under *outdir/fanova_plots/*.

    Per (meta-dataset, regression-dataset):
      - 1D marginal effects (marginals_*.png)
      - 2D pairwise marginal heatmaps (pairwise_marginals_*.png)
      - Importance bar charts: Shapley + ANOVA SS breakdown (importance_*.png)
    Per meta-dataset:
      - Summary grouped bar chart across all datasets (importance_summary_*.png)
    Global:
      - Cross-meta Shapley heatmap (cross_meta_importance_heatmap.png)
    """
    plots_root = outdir / "fanova_plots"

    meta_labels = list(meta_datasets.keys())

    anova_df_all = {"meta_dataset": [], "regression_dataset": [], "term": [], "importance": []}

    for label, agg in meta_datasets.items():
        subdir = plots_root / label

        shap_df = shapley_results.get(label, pd.DataFrame())
        anov_df = anova_results.get(label, pd.DataFrame())

        anova_df_all["meta_dataset"].extend([label] * len(anov_df))
        anova_df_all["regression_dataset"].extend(anov_df["regression_dataset"].tolist())
        anova_df_all["term"].extend(anov_df["term"].tolist())
        anova_df_all["importance"].extend(anov_df["importance"].tolist())

        for dataset_name, g in agg.groupby("Dataset"):
            if any(g[c].nunique() < 2 for c in HP_COLS):
                continue
            #subdir.mkdir(parents=True, exist_ok=True)
            #plot_marginals(g, dataset_name, label, subdir)
            #plot_pairwise_marginals(g, dataset_name, label, subdir)
            #if not shap_df.empty and not anov_df.empty:
            #    plot_importance_barchart(shap_df, anov_df, label, dataset_name, subdir)

        #if not shap_df.empty:
        #    plot_importance_summary(shap_df, label, subdir)

    plots_root.mkdir(parents=True, exist_ok=True)
    plot_cross_meta_heatmap(pivot, "", plots_root, list(meta_datasets.keys()), meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'})
    plot_cross_meta_heatmap(pivot_extra_reg_data, "_extra_reg_data", plots_root, list(meta_datasets.keys()), meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'})

    # build df_all for grid plots
    df_all = {"regression_dataset": [], "meta_dataset": [], "TrainSize": [], "PopulationSize": [], "Generations": [], "TestRMSE": []}
    for label, agg in meta_datasets.items():
        for dataset_name, g in agg.groupby("Dataset"):
            df_all["regression_dataset"].extend([dataset_name] * len(g))
            df_all["meta_dataset"].extend([label] * len(g))
            df_all["TrainSize"].extend(g["TrainSize"].values)
            df_all["PopulationSize"].extend(g["PopulationSize"].values)
            df_all["Generations"].extend(g["Generations"].values)
            df_all["TestRMSE"].extend(g["TestRMSE"].values)
    df_all = pd.DataFrame(df_all)


    # Hierarchical cosine-similarity heatmap grid across all meta-datasets
    plot_hierarchical_similarity_barchart_grid(
        pd.DataFrame(anova_df_all),
        list(meta_datasets.keys()),
        MAIN_DATASETS,
        plots_root,
        meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
    )

    # Plot the grid of marginal-effect plots for all meta-datasets and regression datasets
    plot_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs(
        df_all,
        list(meta_datasets.keys()),
        MAIN_DATASETS,
        plots_root,
        meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
    )

    plot_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs_only_one_meta_label(
        df_all,
        "main",
        MAIN_DATASETS,
        plots_root
    )

    # Plot the grid of pairwise marginal-effect plots for all meta-datasets and regression datasets
    plot_pairwise_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs(
        df_all,
        list(meta_datasets.keys()),
        MAIN_DATASETS,
        plots_root,
        meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
    )

    plot_pairwise_marginals_grid_rows_meta_datasets_cols_dataset_hp_pairs_only_one_meta_label(
        df_all,
        "main",
        MAIN_DATASETS,
        plots_root
    )

    # Plot the grid of importance bar charts for all meta-datasets and regression datasets
    plot_importance_barchart_grid(
        pd.DataFrame(anova_df_all),
        list(meta_datasets.keys()),
        MAIN_DATASETS,
        "",
        plots_root,
        meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
    )

    # Plot the grid of importance bar charts for all meta-datasets and the extra regression datasets
    plot_importance_barchart_grid(
        pd.DataFrame(anova_df_all),
        list(meta_datasets.keys()),
        EXTRA_DATASETS,
        "_extra_reg_data",
        plots_root,
        meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
    )

    shap_values_dict_interactions = {"meta_dataset": [], "regression_dataset": [], "term": [], "importance": []}
    for label, agg in meta_datasets.items():
        agg_2 = aggregate_data_repetitions(agg, log10_transform=True)
        for dataset_name, g in agg_2.groupby("Dataset"):
            if any(g[c].nunique() < 2 for c in HP_COLS):
                continue
            _, _, _, shap_values_pair_interactions = surrogate_shap_dependence(g)
            for term in ["TrainSize", "PopulationSize", "Generations", "TrainSize:PopulationSize", "TrainSize:Generations", "PopulationSize:Generations"]:
                shap_values_dict_interactions["meta_dataset"].append(label)
                shap_values_dict_interactions["regression_dataset"].append(dataset_name)
                shap_values_dict_interactions["term"].append(term)
                shap_values_dict_interactions["importance"].append(shap_values_pair_interactions.get(term))

    # Plot the grid of importance bar charts for only one meta-dataset
    plot_importance_barchart_grid_only_one_meta_label(
        shapley_results.get("main", pd.DataFrame()),
        pd.DataFrame(shap_values_dict_interactions),
        True,
        pd.DataFrame(anova_df_all),
        "main",
        MAIN_DATASETS,
        plots_root
    )
    plot_importance_barchart_grid_only_one_meta_label(
        shapley_results.get("main", pd.DataFrame()),
        pd.DataFrame(shap_values_dict_interactions),
        False,
        pd.DataFrame(anova_df_all),
        "main",
        MAIN_DATASETS,
        plots_root
    )

    print(f"  fANOVA plots written to {plots_root.resolve()}")


# --------------------------------------------------------------------------- #
# 7. Reference validation via the fANOVA library
# --------------------------------------------------------------------------- #

def run_fanova_library_for_dataset(
    df_dataset: pd.DataFrame,
    dataset_name: str,
    meta_label: str,
    outdir: Path,
    target: str = "log10_TestRMSE",
) -> pd.DataFrame:
    """Run the fANOVA library (automl/fanova) on one dataset's aggregated grid,
    generate *all* its standard plots via ``Visualizer.create_all_plots()``, and
    return a DataFrame of importance values for comparison with our exact
    closed-form decomposition.

    The library fits a random-forest surrogate and then numerically integrates
    over the ConfigSpace to estimate each hyperparameter's variance contribution
    -- this is the classic *approximate* fANOVA.  Differences from our exact
    grid method arise from (a) RF approximation error and (b) continuous-space
    integration vs discrete averaging over grid levels.

    Requires: fanova, ConfigSpace  (pip install fanova configspace)
    """
    try:
        import fanova as _fanova_lib
        import fanova.visualizer as fvis
        import ConfigSpace as CS
        import ConfigSpace.hyperparameters as CSH
    except ImportError as exc:
        print(
            f"[skip] fanova/ConfigSpace not importable ({exc}); "
            "install with:  pip install fanova configspace"
        )
        return pd.DataFrame()

    # ---- compatibility patches (fANOVA was written for NumPy < 1.20 / older pyrfr) ----

    # 1. np.float / np.int / np.bool removed in NumPy 1.24 -- restore aliases.
    for _alias, _builtin in [("float", float), ("int", int), ("bool", bool),
                              ("complex", complex), ("object", object)]:
        if not hasattr(np, _alias):
            setattr(np, _alias, _builtin)  # type: ignore[attr-defined]

    # 2. marginal_prediction_stat_of_tree() returns a raw SwigPyObject when the
    #    return type is registered in _regression but the Python wrapper class
    #    lives in pyrfr._util -- a cross-module SWIG type-resolution failure.
    #    Fix: monkey-patch fANOVA._fANOVA__compute_marginals on the *instance*
    #    so that it calls _util C-extension functions directly instead of methods
    #    on the (unbound) SwigPyObject.  The patch is applied after fANOVA() is
    #    constructed, just before quantify_importance() triggers the computation.
    def _patch_fanova_compute_marginals(f_obj: object) -> None:
        import itertools as _it
        import ctypes as _ctypes
        import pyrfr
        import pyrfr.util as _pu
        _util_c = _pu._util

        # The root cause: marginal_prediction_stat_of_tree() returns a raw
        # SwigPyObject whose SWIG type-info pointer (ty) comes from _regression's
        # type table, not from _util's table.  _util's C functions check for an
        # exact pointer match against their own table → type error.
        #
        # Fix: copy the "good" ty pointer from a freshly-created _util object and
        # overwrite the bad one using ctypes before calling any _util function.
        # SwigPyObject layout (CPython 3, 64-bit):
        #   ob_refcnt (8) | ob_type (8) | ptr (8) | ty (8) | own (4) | ...
        _TY_OFFSET = 24
        _ref = _pu.weighted_running_stats()
        _good_ty = _ctypes.c_ssize_t.from_address(id(_ref.this) + _TY_OFFSET).value

        def _fix_ty(swig_obj: object) -> object:
            try:
                _ctypes.c_ssize_t.from_address(
                    id(swig_obj) + _TY_OFFSET
                ).value = _good_ty
            except Exception:
                pass
            return swig_obj

        def _wrs_mean(obj: object) -> float:
            try:
                return obj.mean()    # type: ignore[union-attr]
            except AttributeError:
                return _util_c.weighted_running_stats_mean(_fix_ty(obj))

        def _wrs_sow(obj: object) -> float:
            try:
                return obj.sum_of_weights()   # type: ignore[union-attr]
            except AttributeError:
                return _util_c.weighted_running_stats_sum_of_weights(_fix_ty(obj))

        def _compute_marginals_fixed(self: object, dimensions: tuple) -> None:
            # Normalise to tuple (quantify_importance may pass a list).
            dimensions = tuple(dimensions)
            # Cache check (unchanged from original).
            if dimensions in self.V_U_individual:   # type: ignore[attr-defined]
                return
            # Ensure all lower-order marginals are computed first (unchanged logic).
            for k in range(1, len(dimensions)):
                for sub_dims in _it.combinations(dimensions, k):
                    if sub_dims not in self.V_U_total:   # type: ignore[attr-defined]
                        self._fANOVA__compute_marginals(sub_dims)  # type: ignore[attr-defined]

            self.V_U_individual[dimensions] = []  # type: ignore[attr-defined]
            self.V_U_total[dimensions] = []        # type: ignore[attr-defined]
            for tree_idx in range(len(self.all_midpoints)):  # type: ignore[attr-defined]
                midpoints = [self.all_midpoints[tree_idx][dim] for dim in dimensions]  # type: ignore[attr-defined]
                sizes     = [self.all_sizes[tree_idx][dim]     for dim in dimensions]  # type: ignore[attr-defined]
                stat = pyrfr.util.weighted_running_stats()

                prod_midpoints = _it.product(*midpoints)
                prod_sizes     = _it.product(*sizes)

                # FIX 1: dtype=float instead of removed np.float
                sample = np.full(self.n_dims, np.nan, dtype=float)  # type: ignore[attr-defined]

                for _i, (m, s) in enumerate(zip(prod_midpoints, prod_sizes)):
                    sample[list(dimensions)] = list(m)
                    ls = self.the_forest.marginal_prediction_stat_of_tree(  # type: ignore[attr-defined]
                        tree_idx, sample.tolist()
                    )
                    # FIX 2: use _wrs_mean/_wrs_sow to handle raw SwigPyObject
                    ls_mean = _wrs_mean(ls)
                    if not np.isnan(ls_mean):
                        stat.push(ls_mean,
                                  np.prod(np.array(s)) * _wrs_sow(ls))

                V_U_total      = np.nan
                V_U_individual = np.nan
                if stat.sum_of_weights() > 0:
                    V_U_total      = stat.variance_population()
                    V_U_individual = stat.variance_population()
                    for k in range(1, len(dimensions)):
                        for sub_dims in _it.combinations(dimensions, k):
                            V_U_individual -= self.V_U_individual[sub_dims][tree_idx]  # type: ignore[attr-defined]
                    V_U_individual = np.clip(V_U_individual, 0, np.inf)

                self.V_U_individual[dimensions].append(V_U_individual)  # type: ignore[attr-defined]
                self.V_U_total[dimensions].append(V_U_total)            # type: ignore[attr-defined]

        import types as _types
        # Name-mangled private method on the *instance* (overrides class method).
        f_obj._fANOVA__compute_marginals = _types.MethodType(  # type: ignore[attr-defined]
            _compute_marginals_fixed, f_obj
        )

    # ---- end compatibility patches ------------------------------------------

    d = df_dataset.copy()

    # ConfigSpace: use log-uniform for HPs that span more than one order of magnitude.
    cs = CS.ConfigurationSpace(seed=0)
    for hp in HP_COLS:
        lo = float(d[hp].min())
        hi = float(d[hp].max())
        use_log = lo > 0 and (hi / lo) >= 10
        cs.add(
            CSH.UniformFloatHyperparameter(hp, lower=lo, upper=hi, log=use_log)
        )

    # Pass a labeled DataFrame whose columns follow ConfigSpace's HP ordering
    # (suppresses the library's column-order warning).
    cs_hp_order = [h.name for h in list(cs.values())]
    X = d[cs_hp_order].astype(float)
    Y = d[target].values

    f = _fanova_lib.fANOVA(X, Y, config_space=cs)
    _patch_fanova_compute_marginals(f)

    # Importance values --------------------------------------------------------
    rows = []
    for hp in HP_COLS:
        key = (hp,)
        imp = f.quantify_importance(key)
        rows.append({
            "meta_dataset": meta_label,
            "regression_dataset": dataset_name,
            "term": hp,
            "fanova_individual": imp[key]["individual importance"],
            "fanova_total":      imp[key]["total importance"],
        })
    for hp_a, hp_b in _HP_PAIRS:
        key = (hp_a, hp_b)
        imp = f.quantify_importance(key)
        rows.append({
            "meta_dataset": meta_label,
            "regression_dataset": dataset_name,
            "term": f"{hp_a}:{hp_b}",
            "fanova_individual": imp[key]["individual importance"],
            "fanova_total":      imp[key]["total importance"],
        })

    lib_df = pd.DataFrame(rows)

    # fANOVA visualizer: all standard plots -----------------------------------
    subdir = outdir / f"lib_plots_{meta_label}_{_safe_fname(dataset_name)}"
    subdir.mkdir(parents=True, exist_ok=True)
    try:
        vis = fvis.Visualizer(f, cs, str(subdir))
        vis.create_all_plots()
        print(f"  [fanova-lib] plots saved → {subdir}")
    except Exception as exc:
        print(
            f"[warning] fANOVA Visualizer failed for {meta_label}/{dataset_name}: {exc}"
        )

    return lib_df


def plot_fanova_library_comparison(
    exact_anova: pd.DataFrame,
    exact_shapley: pd.DataFrame,
    lib_df: pd.DataFrame,
    meta_label: str,
    dataset_name: str,
    outdir: Path,
) -> Path:
    """Side-by-side comparison of our exact decomposition vs the fANOVA library.

    Panel A (main-effect importance):
        Exact  = main-effect SS for each HP / total SS
        Library = ``individual importance`` from fANOVA (excludes interaction share)
    Panel B (total HP importance):
        Exact  = Shapley importance (distributes interaction SS via Shapley)
        Library = ``total importance`` from fANOVA (also distributes interactions)

    The two methods should agree in ranking and be close in magnitude; residual
    differences reflect the RF-surrogate approximation and the continuous-vs-
    discrete integration difference.
    """
    import matplotlib.pyplot as plt

    anov_sub = exact_anova[exact_anova["regression_dataset"] == dataset_name]
    total_ss = anov_sub["sum_sq"].sum()
    exact_main = {
        hp: anov_sub.loc[anov_sub["term"] == hp, "sum_sq"].sum() / total_ss
        for hp in HP_COLS
    }
    shap_sub = exact_shapley[exact_shapley["regression_dataset"] == dataset_name]
    exact_shap = dict(zip(shap_sub["hyperparameter"], shap_sub["shapley_importance"]))

    lib_sub = lib_df[lib_df["regression_dataset"] == dataset_name]
    lib_ind = dict(zip(lib_sub["term"], lib_sub["fanova_individual"]))
    lib_tot = dict(zip(lib_sub["term"], lib_sub["fanova_total"]))

    x = np.arange(len(HP_COLS))
    width = 0.35
    c_exact = "#4C72B0"
    c_lib   = "#DD8452"

    fig, (ax_main, ax_shap) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Exact grid ANOVA  vs  fANOVA library (RF surrogate)\n"
        f"{meta_label}  /  {dataset_name}",
        fontsize=10,
    )

    # Panel A: main-effect importance
    ax_main.bar(x - width / 2, [exact_main.get(h, 0) for h in HP_COLS],
                width=width, color=c_exact, label="Exact — main SS / total SS")
    ax_main.bar(x + width / 2, [lib_ind.get(h, 0) for h in HP_COLS],
                width=width, color=c_lib,   label="fANOVA lib — individual importance",
                alpha=0.85)
    ax_main.set_xticks(x)
    ax_main.set_xticklabels(HP_COLS, rotation=15, ha="right")
    ax_main.set_ylim(0, 1.1)
    ax_main.set_ylabel("Importance")
    ax_main.set_title("Main-effect importance")
    ax_main.legend(fontsize=8)
    ax_main.grid(True, axis="y", alpha=0.3)

    # Panel B: total importance (Shapley vs fANOVA total)
    ax_shap.bar(x - width / 2, [exact_shap.get(h, 0) for h in HP_COLS],
                width=width, color=c_exact, label="Exact — Shapley importance")
    ax_shap.bar(x + width / 2, [lib_tot.get(h, 0) for h in HP_COLS],
                width=width, color=c_lib,   label="fANOVA lib — total importance",
                alpha=0.85)
    ax_shap.set_xticks(x)
    ax_shap.set_xticklabels(HP_COLS, rotation=15, ha="right")
    ax_shap.set_ylim(0, 1.1)
    ax_shap.set_ylabel("Importance")
    ax_shap.set_title("Total HP importance")
    ax_shap.legend(fontsize=8)
    ax_shap.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out = outdir / f"comparison_{meta_label}_{_safe_fname(dataset_name)}{EXT}"
    plt.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def validate_with_fanova_library(
    meta_datasets: Dict[str, pd.DataFrame],
    anova_results: Dict[str, pd.DataFrame],
    shapley_results: Dict[str, pd.DataFrame],
    outdir: Path,
) -> None:
    """Orchestrate the fANOVA library reference validation for every
    (meta-dataset, regression-dataset) pair.

    Outputs under *outdir/fanova_lib_validation/*:
      lib_plots_{meta}_{dataset}/   — all plots produced by fANOVA Visualizer
      comparison_{meta}_{dataset}.png  — exact vs library side-by-side
      fanova_lib_importance.csv     — library importance values (all pairs)
    """
    val_root = outdir / "fanova_lib_validation"
    val_root.mkdir(parents=True, exist_ok=True)

    all_lib = []
    for label, agg in meta_datasets.items():
        anov_df = anova_results.get(label, pd.DataFrame())
        shap_df = shapley_results.get(label, pd.DataFrame())

        for dataset_name, g in agg.groupby("Dataset"):
            if any(g[c].nunique() < 2 for c in HP_COLS):
                continue
            lib_df = run_fanova_library_for_dataset(g, dataset_name, label, val_root)
            if lib_df.empty:
                # fanova not installed — abort the whole block cleanly.
                return
            all_lib.append(lib_df)

            if not anov_df.empty and not shap_df.empty:
                plot_fanova_library_comparison(
                    anov_df, shap_df, lib_df, label, dataset_name, val_root
                )

    if all_lib:
        lib_all = pd.concat(all_lib, ignore_index=True)
        lib_all.to_csv(val_root / "fanova_lib_importance.csv", index=False)
        print(f"  fANOVA library validation written to {val_root.resolve()}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parse_labeled_paths(items: Iterable[str]) -> Dict[str, str]:
    """Parse 'path=label' CLI items into {label: path}."""
    out = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"Expected path=label, got: {item}")
        path, label = item.split("=", 1)
        out[label] = path
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", required=True, help="CSV path for the main train meta-dataset")
    p.add_argument("--validation", required=True, help="CSV path for the validation meta-dataset (larger hyperparams)")
    p.add_argument("--other", nargs="*", default=[], help="path=label pairs for other GP implementations/variants meta-datasets")
    p.add_argument("--fset", default="sum_sub_mul_div", help="Fset value to keep, using underscore-joined names (default: sum_sub_mul_div)")
    p.add_argument("--max-not-large", type=int, default=1000, help="Cap for 'not large' filter on main dataset")
    p.add_argument("--seed-min-main", type=int, default=1)
    p.add_argument("--seed-max-main", type=int, default=20)
    p.add_argument("--seed-min-validation", type=int, default=21)
    p.add_argument("--seed-max-validation", type=int, default=30)
    p.add_argument("--outdir", required=True)
    p.add_argument("--reverse-main-validation", action="store_true", help="Swap main and validation datasets (for testing)")
    p.add_argument("--only-show-main", action="store_true", help="Only show main dataset in plots (for testing)")
    p.add_argument("--dependence-plots", action="store_true",
                   help="Also fit RF surrogates and save SHAP dependence plots (requires shap)")
    p.add_argument("--fanova-lib-validation", action="store_true",
                   help="Run the fANOVA library as a reference and compare with exact results "
                        "(requires: pip install fanova configspace)")
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    actual_fset = args.fset.replace(",", "_")
    if actual_fset != args.fset:
        print(f"[warning] Replacing commas with underscores in fset: '{args.fset}' -> '{actual_fset}'")
        args.fset = actual_fset

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    meta_datasets: Dict[str, pd.DataFrame] = {}

    # Main (seen) train partition, restricted to "not large" as in the draft.
    main_agg = load_and_aggregate(
        args.main, fset=args.fset,
        seed_min=args.seed_min_main, seed_max=args.seed_max_main,
        max_not_large=args.max_not_large, aggregate_repetitions=False, log10_transform=False, only_strict_subset_of_hp=None
    )
    meta_datasets["main"] = main_agg

    # Validation partition: later seeds, no upper cap (includes larger hyperparams).
    val_agg = load_and_aggregate(
        args.validation, fset=args.fset,
        seed_min=args.seed_min_validation, seed_max=args.seed_max_validation,
        max_not_large=None, aggregate_repetitions=False, log10_transform=False, only_strict_subset_of_hp=None
    )
    meta_datasets["validation"] = val_agg

    # Main restricted (seen) train partition, restricted to "not large" as in the draft.
    main_agg = load_and_aggregate(
        args.main, fset=args.fset,
        seed_min=args.seed_min_main, seed_max=args.seed_max_main,
        max_not_large=args.max_not_large, aggregate_repetitions=False, log10_transform=False, only_strict_subset_of_hp={50, 100, 200, 500}
    )
    meta_datasets["small main"] = main_agg

    # Validation partition: later seeds, no upper cap (includes larger hyperparams).
    val_agg = load_and_aggregate(
        args.validation, fset=args.fset,
        seed_min=args.seed_min_validation, seed_max=args.seed_max_validation,
        max_not_large=None, aggregate_repetitions=False, log10_transform=False, only_strict_subset_of_hp={50, 100, 200, 500}
    )
    meta_datasets["small validation"] = val_agg

    if args.reverse_main_validation:
        if "main" not in meta_datasets or "validation" not in meta_datasets:
            raise ValueError("Cannot reverse main and validation datasets: one is missing")
        meta_datasets["main"], meta_datasets["validation"] = meta_datasets["validation"], meta_datasets["main"]
        meta_datasets["small main"], meta_datasets["small validation"] = meta_datasets["small validation"], meta_datasets["small main"]
        print("[info] Reversed main and validation datasets")

    if args.only_show_main:
        if "main" not in meta_datasets:
            raise ValueError("Cannot only show main dataset: main is missing")
        # drop validation only, if you do not want other GP implementations, just do not put them in the --other argument
        meta_datasets = {"main": meta_datasets["main"], "small main": meta_datasets["small main"]}
        print("[info] Only showing main dataset in plots")

    # Other GP implementations/variants (different CSV schema: needs conversion first).
    other_paths = _parse_labeled_paths(args.other)
    for label, path in other_paths.items():
        other_agg = load_and_aggregate(
            load_other_gp_csv(path), fset=args.fset, max_not_large=None, aggregate_repetitions=False, log10_transform=False, only_strict_subset_of_hp={50, 100, 200, 500}
        )
        meta_datasets[label] = other_agg

    meta_labels = []
    # Grid completeness diagnostic (save for every meta-dataset).
    for label, agg in meta_datasets.items():
        meta_labels.append(label)
        gc = grid_completeness(aggregate_data_repetitions(agg, log10_transform=True))
        #gc.to_csv(outdir / f"grid_completeness_{label}.csv", index=False)
        incomplete = gc[gc["completeness"] < 1.0]
        if not incomplete.empty:
            print(f"[warning] {label}: incomplete factorial grid for datasets:\n{incomplete}")

    # Per-meta-dataset ANOVA + Shapley.
    anova_results, shapley_results = {}, {}
    for label, agg in meta_datasets.items():
        res = analyze_one_meta_dataset(aggregate_data_repetitions(agg, log10_transform=True), label)
        anova_results[label] = res["anova"]
        shapley_results[label] = res["shapley"]
        res["anova"].to_csv(outdir / f"anova_{label}.csv", index=False)
        res["shapley"].to_csv(outdir / f"shapley_{label}.csv", index=False)

    # Cross-meta-dataset comparison.
    pivot, corr_df = compare_importance_rankings(shapley_results, use_extra_reg_datasets=False, meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'})
    pivot.to_csv(outdir / "shapley_importance_comparison_matrix.csv")
    corr_df.to_csv(outdir / "shapley_ranking_spearman_correlations.csv", index=False)

    # Cross-meta-dataset comparison.
    pivot_extra_reg_data, corr_df_extra_reg_data = compare_importance_rankings(shapley_results, use_extra_reg_datasets=True, meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'})
    pivot_extra_reg_data.to_csv(outdir / "shapley_importance_comparison_matrix_extra_reg_data.csv")
    corr_df_extra_reg_data.to_csv(outdir / "shapley_ranking_spearman_correlations_extra_reg_data.csv", index=False)

    print("\n=== Shapley importance comparison matrix (rows=regression_dataset x hyperparameter, cols=meta_dataset) ===")
    print(pivot)
    print("\n=== Spearman rank correlation of importance across meta-datasets ===")
    print(corr_df)

    check_gp_systems_performance_to_boxplot(
        meta_datasets,
        list(meta_datasets.keys()),
        MAIN_DATASETS,
        500,
        500,
        500,
        outdir,
        meta_labels_to_exclude=['main'],
        meta_labels_to_rename={'small main': 'rustgp'}
    )

    check_single_hyperparameter_value_performance_to_boxplot(
        {mm: meta_datasets[mm] for mm in ['gsgp', 'slim']},
        ['gsgp', 'slim'],
        MAIN_DATASETS,
        [50, 100, 200, 500],
        {'gsgp': "#6B4FDE", 'slim': "#E4303F"},
        outdir,
        meta_labels_to_exclude=['main'],
        meta_labels_to_rename={'small main': 'rustgp'}
    ) 

    compute_spearman_rank_correlation_heatmap_among_meta_datasets(
        meta_datasets, use_extra_reg_datasets=False, outdir=outdir, meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
    )
    compute_spearman_rank_correlation_heatmap_among_meta_datasets(
        meta_datasets, use_extra_reg_datasets=True, outdir=outdir, meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
    )

    # fANOVA-style plots (always generated).
    print("\nGenerating fANOVA plots...")
    generate_fanova_plots(meta_datasets, anova_results, shapley_results, pivot, pivot_extra_reg_data, outdir)

    # Optional fANOVA library reference validation.
    if args.fanova_lib_validation:
        print("\nRunning fANOVA library reference validation...")
        validate_with_fanova_library(meta_datasets, anova_results, shapley_results, outdir)

    # Optional visual diagnostics.
    if args.dependence_plots:
        import matplotlib.pyplot as plt
        import shap
        shap_values_dict = {}
        for label, agg in meta_datasets.items():
            agg_2 = aggregate_data_repetitions(agg, log10_transform=True)
            for dataset_name, g in agg_2.groupby("Dataset"):
                if any(g[c].nunique() < 2 for c in HP_COLS):
                    continue
                shap_values, X, model = surrogate_shap_dependence_exact(g)
                shap_values_dict[label + "_" + dataset_name] = (shap_values, X, model)
                #for feat in X.columns:
                    #shap.plots.scatter(shap_values[:, feat], show=False)
                    #plt.title(f"{label} / {dataset_name}: {feat}")
                    #plt.tight_layout()
                    #fname = outdir / f"shap_dependence_{label}_{dataset_name}_{feat}{EXT}"
                    #plt.savefig(fname, dpi=DPI)
                    #plt.close("all")

        plot_scatter_shap_dependence_grid_plot(
            shap_values_dict,
            list(meta_datasets.keys()),
            MAIN_DATASETS,
            outdir,
            meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
        )

        plot_scatter_shap_dependence_grid_plot_only_one_meta_label(
            shap_values_dict,
            "main",
            MAIN_DATASETS,
            outdir
        )

        plot_scatter_shap_dependence_grid_plot_pairs(
            shap_values_dict,
            list(meta_datasets.keys()),
            MAIN_DATASETS,
            outdir,
            meta_labels_to_exclude=['main'], meta_labels_to_rename={'small main': 'rustgp'}
        )

        plot_scatter_shap_dependence_grid_plot_pairs_only_one_meta_label(
            shap_values_dict,
            "main",
            MAIN_DATASETS,
            outdir
        )

    print(f"\nAll outputs written to {outdir.resolve()}")


if __name__ == "__main__":
    main()
