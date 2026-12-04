import math
import statistics
import sys
import json
import os
import random
import joblib
from pathlib import Path
#from pysr import PySRRegressor
from typing import Any, List, Tuple
import matplotlib.colorbar as colorbar
import matplotlib.colors as mcolors
from collections.abc import Callable
import seaborn as sns

import numpy as np
import pandas as pd

from sklearn.metrics import make_scorer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.linear_model import LinearRegression, ElasticNet, ElasticNetCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, train_test_split, KFold
from scipy.stats import spearmanr, rankdata
from sympy import Symbol
import sympy

from stat_test import is_mannwhitneyu_passed, is_kruskalwallis_passed, perform_mannwhitneyu_holm_bonferroni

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

# =====================================p
# Helper functions
# =====================================

def spearman_footrule(ground_truth_ranking: np.ndarray, predicted_ranking: np.ndarray) -> float:
    """
    Calculate normalized Spearman's footrule distance between two rankings.
    Optimized O(n) implementation using position lookup.
    
    Args:
        ground_truth_ranking: Array of indices in ground truth rank order
        predicted_ranking: Array of indices in predicted rank order
    
    Returns:
        Normalized Spearman's footrule distance in range [0, 1] (0 = perfect, 1 = worst)
    """
    n = len(ground_truth_ranking)
    
    # Create position lookup: maps element -> position in predicted ranking
    position_map = {elem: idx for idx, elem in enumerate(predicted_ranking)}
    
    # Vectorized distance calculation
    distances = np.array([abs(i - position_map[elem]) for i, elem in enumerate(ground_truth_ranking)])
    total_distance = distances.sum()
    
    # Normalize to [0, 1] by dividing by maximum possible distance
    if n % 2 == 0:
        max_distance = n * n / 2.0
    else:
        max_distance = (n * n - 1.0) / 2.0
    
    normalized = total_distance / max_distance
    
    return normalized


def spearman_footrule_tie_invariant(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate normalized Spearman's footrule distance with tie-invariant ranking.
    Uses fractional (averaged) ranks for tied values, ensuring consistent handling
    of predictions or ground truth values that are equal.
    
    This version directly takes the values (not pre-computed rankings) and computes
    fractional ranks where tied values get the average of the ranks they would occupy.
    
    Args:
        y_true: Ground truth values (not rankings)
        y_pred: Predicted values (not rankings)
    
    Returns:
        Normalized Spearman's footrule distance in range [0, 1] (0 = perfect, 1 = worst)
    
    Example:
        >>> y_true = np.array([1.0, 2.0, 2.0, 3.0])  # Two tied values
        >>> y_pred = np.array([1.1, 2.1, 2.0, 3.2])
        >>> spearman_footrule_tie_invariant(y_true, y_pred)
        # Ties at positions 2-3 get fractional rank 2.5 each
    """
    n = len(y_true)
    
    # Compute fractional ranks for both arrays (ties get averaged ranks)
    # method='average': assign the average of ranks that would have been assigned to tied values
    # Lower values get lower ranks (rank 1 = smallest value)
    ranks_true = rankdata(y_true, method='average')
    ranks_pred = rankdata(y_pred, method='average')
    
    # Calculate footrule distance: sum of absolute differences in ranks
    total_distance = np.sum(np.abs(ranks_true - ranks_pred))
    
    # Normalize to [0, 1] by dividing by maximum possible distance
    if n % 2 == 0:
        max_distance = n * n / 2.0
    else:
        max_distance = (n * n - 1.0) / 2.0
    
    normalized = total_distance / max_distance
    
    return normalized


def spearman_footrule_scorer(y_true, y_pred):
    """
    Custom scorer for Spearman footrule similarity (for use with cross-validation).
    Converts distance [0, 1] to similarity where higher is better.
    
    Returns:
        Similarity score where 1 = perfect ranking, 0 = worst possible ranking
    """
    ground_truth_ranking = np.argsort(y_true)
    predicted_ranking = np.argsort(y_pred)
    distance = spearman_footrule(ground_truth_ranking, predicted_ranking)
    # Convert distance [0, 1] to similarity [1, 0] where higher is better
    return 1.0 - distance


def spearman_footrule_tie_invariant_scorer(y_true, y_pred):
    """
    Custom scorer for tie-invariant Spearman footrule similarity.
    Uses fractional ranks for tied values, ensuring consistent handling of ties.
    Converts distance [0, 1] to similarity where higher is better.
    
    Returns:
        Similarity score where 1 = perfect ranking, 0 = worst possible ranking
    """
    distance = spearman_footrule_tie_invariant(y_true, y_pred)
    # Convert distance [0, 1] to similarity [1, 0] where higher is better
    return 1.0 - distance


def load_single_results_file(dataset_name: str, fset: str, train_size: int, pop: int, gens: int, seed_index: int) -> dict:
    inf_str = '∞'
    if ',' in fset:
        fset = fset.replace(',', '_')
    file_path = f'../results/{dataset_name}/{fset}/size{train_size}_pop{pop}_gen{gens}_seed{seed_index}.csv'
    if not os.path.exists(file_path):
        print(f'File {file_path} does not exist.', file=sys.stderr)
        if (seed_index < 21 and train_size <= 1000 and pop <= 1000 and gens <= 1000) or (seed_index >= 21):
            with open('missing.txt', 'a+') as f:
                f.write(f'{dataset_name};{seed_index};{fset.replace("_",",")};{train_size};{pop};{gens};params/config.toml;missing')
                f.write('\n')
        return {}
    data = pd.read_csv(file_path, delimiter=',')
    data = data.iloc[data.shape[0] - 1]
    train_mse = data['training_fitness'][1:-1]
    test_mse = data['validation_fitness'].split(';')[0][1:-1]
    test_mae = data['validation_fitness'].split(';')[1][1:-1]
    test_r2 = data['validation_fitness'].split(';')[2][1:-1]
    diversity = data['diversity']

    actual_data = {
        'train_rmse': math.sqrt(float(train_mse)) if train_mse != inf_str else float('1e+100'),
        'test_rmse': math.sqrt(float(test_mse)) if test_mse != inf_str else float('1e+100'),
        'test_mae': float(test_mae) if test_mae != inf_str else float('1e+100'),
        'test_r2': float(test_r2) if test_r2 != inf_str else float('1e+100'),
        'diversity': float(diversity) if diversity != inf_str else float('1e+100'),
    }

    return actual_data


# =====================================
# Aggregating results files together
# =====================================

def aggregate_results_files(dataset_names: list[str], fset_list: list[str], train_size_list: list[int], pop_list: list[int], gens_list: list[int], seed_indexes: List[int], persist: bool, ignore_missing: bool) -> dict:
    return add_to_aggregate_results_files(dict(), dataset_names, fset_list, train_size_list, pop_list, gens_list, seed_indexes, persist=persist, ignore_missing=ignore_missing)


def add_to_aggregate_results_files(aggregated_results: dict, dataset_names: list[str], fset_list: list[str], train_size_list: list[int], pop_list: list[int], gens_list: list[int], seed_indexes: List[int], persist: bool, ignore_missing: bool) -> dict:
    # KEYS: dataset_name -> fset -> train_size -> pop -> gens -> metric -> list of values (one per seed)
    metrics = ['train_rmse', 'test_rmse', 'test_mae', 'test_r2', 'diversity']
    ok = True
    for dataset_name in dataset_names:
        if dataset_name not in aggregated_results:
            aggregated_results[dataset_name] = {}
        print(dataset_name)
        for fset in fset_list:
            print(f'  {fset}')
            if fset not in aggregated_results[dataset_name]:
                aggregated_results[dataset_name][fset] = {}
            for train_size in train_size_list:
                if train_size not in aggregated_results[dataset_name][fset]:
                    aggregated_results[dataset_name][fset][train_size] = {}
                for pop in pop_list:
                    if pop not in aggregated_results[dataset_name][fset][train_size]:
                        aggregated_results[dataset_name][fset][train_size][pop] = {}
                    for gens in gens_list:
                        if gens not in aggregated_results[dataset_name][fset][train_size][pop]:
                            aggregated_results[dataset_name][fset][train_size][pop][gens] = {}
                        for seed_index in seed_indexes:
                            result = load_single_results_file(dataset_name, fset, train_size, pop, gens, seed_index)
                            if result:
                                for metric in metrics:
                                    if metric not in aggregated_results[dataset_name][fset][train_size][pop][gens]:
                                        aggregated_results[dataset_name][fset][train_size][pop][gens][metric] = []
                                    aggregated_results[dataset_name][fset][train_size][pop][gens][metric].append(result[metric])
                            else:
                                if not ignore_missing:
                                    ok = False
    if ok and persist:
        with open('aggregated_results.json', 'w') as f:
            json.dump(aggregated_results, f, indent=4)
    return aggregated_results if ok else {}


def from_data_to_csv(data: dict):
    df = {"SeedIndex": [], "Dataset": [], "Fset": [], "TrainSize": [], "PopulationSize": [], "Generations": [], "TrainRMSE": [], "TestRMSE": []}
    for dataset_name in data:
        for fset in data[dataset_name]:
            for train_size in data[dataset_name][fset]:
                for pop in data[dataset_name][fset][train_size]:
                    for gens in data[dataset_name][fset][train_size][pop]:
                        for seed_index in range(len(data[dataset_name][fset][train_size][pop][gens]['train_rmse'])):
                            if len(data[dataset_name][fset][train_size][pop][gens]['train_rmse']) == 10:
                                actual_seed_index = seed_index + 20 + 1
                            elif len(data[dataset_name][fset][train_size][pop][gens]['train_rmse']) == 20 or len(data[dataset_name][fset][train_size][pop][gens]['train_rmse']) == 30:
                                actual_seed_index = seed_index + 1
                            else:
                                raise ValueError(f"Unexpected number of seeds for {dataset_name}, {fset}, {train_size}, {pop}, {gens}: {len(data[dataset_name][fset][train_size][pop][gens]['train_rmse'])}")
                            df["SeedIndex"].append(actual_seed_index)
                            df["Dataset"].append(dataset_name)
                            df["Fset"].append(fset.replace(',', '_'))
                            df["TrainSize"].append(int(train_size))
                            df["PopulationSize"].append(int(pop))
                            df["Generations"].append(int(gens))
                            df["TrainRMSE"].append(float(data[dataset_name][fset][train_size][pop][gens]['train_rmse'][seed_index]))
                            df["TestRMSE"].append(float(data[dataset_name][fset][train_size][pop][gens]['test_rmse'][seed_index]))
    df = pd.DataFrame(df)
    df.to_csv('all_results.csv', index=False)
    return df


# =====================================
# Meta-Datasets
# =====================================

def separate_train_test_for_fset(df: pd.DataFrame, fset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    fsets_ids = {
        "sum,sub,mul,div": 1,
        "sum,sub,mul,div,pow": 2,
        "sum,sub,mul,div,sin,cos,log": 3,
        "sum,sub,mul,div,square,cube,sqrt": 4,
        "sum,sub,mul,div,tanh": 5,
    }
    df_fset = df[df['Fset'] == fset.replace(',', '_')]
    # To build full training data, filter the df_set to take only rows with SeedIndex in 1-20 inclusive and with TrainSize, PopulationSize, Generations that are <= 1000, and then take the corresponding TestRMSE as target variable and the rest of the columns as features.
    train_df = df_fset[(df_fset['SeedIndex'] >= 1) & (df_fset['SeedIndex'] <= 20) & (df_fset['TrainSize'] <= 1000) & (df_fset['PopulationSize'] <= 1000) & (df_fset['Generations'] <= 1000)]
    # To build full test data, filter the df_set to take only rows with SeedIndex in 21-30 inclusive, and then take the corresponding TestRMSE as target variable and the rest of the columns as features.
    test_df = df_fset[(df_fset['SeedIndex'] >= 21) & (df_fset['SeedIndex'] <= 30)]
    train_df.to_csv(f'meta_datasets/full_train_fset{fsets_ids[fset]}.csv', index=False)
    test_df.to_csv(f'meta_datasets/full_test_fset{fsets_ids[fset]}.csv', index=False)
    return train_df, test_df


def prepare_train_val_test_splits(fset_id: int, random_state: int, val_ratio: float = 0.2, logscaletarget: bool = False):
    train_df = pd.read_csv(f'meta_datasets/full_train_fset{fset_id}.csv')
    test_df = pd.read_csv(f'meta_datasets/full_test_fset{fset_id}.csv')
    
    train_data, val_data = train_test_split(
        train_df, test_size=val_ratio, random_state=random_state, 
        stratify=train_df['Dataset'], shuffle=True
    )
    
    datasets = train_data['Dataset'].unique()
    norm_params = {}
    
    for dataset in datasets:
        dataset_train = train_data[train_data['Dataset'] == dataset]
        
        # Apply log10 transformation if enabled
        if logscaletarget:
            dataset_train_log = dataset_train.copy()
            dataset_train_log['TestRMSE'] = np.log10(dataset_train_log['TestRMSE'])
            # After log10, 1e+100 becomes 100.0, so we filter for values < 100
            valid_values = dataset_train_log[dataset_train_log['TestRMSE'] < 100.0]['TestRMSE']
        else:
            valid_values = dataset_train[dataset_train['TestRMSE'] < 1e+100]['TestRMSE']
        
        max_value = valid_values.max()
        percentile_1 = np.percentile(valid_values, 25)
        norm_params[dataset] = {'max': max_value, 'p1': percentile_1}
    
    def normalize_df(df, params):
        df = df.copy()
        for dataset in df['Dataset'].unique():
            mask = df['Dataset'] == dataset
            p = params[dataset]
            
            # Apply log10 transformation if enabled
            if logscaletarget:
                df.loc[mask, 'TestRMSE'] = np.log10(df.loc[mask, 'TestRMSE'])
                # Replace log10(1e+100) = 100.0 with max + p1
                df.loc[mask, 'TestRMSE'] = df.loc[mask, 'TestRMSE'].replace(100.0, p['max'] + p['p1'])
            else:
                df.loc[mask, 'TestRMSE'] = df.loc[mask, 'TestRMSE'].replace(1e+100, p['max'] + p['p1'])
            
            df.loc[mask, 'TestRMSE'] = df.loc[mask, 'TestRMSE'] / p['max']
        return df
    
    train_data = normalize_df(train_data, norm_params)
    train_data_for_eval = train_data.copy()

    train_data = train_data.groupby(['TrainSize', 'PopulationSize', 'Generations'], as_index=False)['TestRMSE'].median()
    train_data_for_eval = train_data_for_eval.groupby(['Dataset', 'TrainSize', 'PopulationSize', 'Generations'], as_index=False)['TestRMSE'].median()
    val_data = val_data.groupby(['Dataset', 'TrainSize', 'PopulationSize', 'Generations'], as_index=False)['TestRMSE'].median()
    test_df = test_df.groupby(['Dataset', 'TrainSize', 'PopulationSize', 'Generations'], as_index=False)['TestRMSE'].median()
    
    minimal_test_df = test_df.copy()
    minimal_test_df = minimal_test_df[(minimal_test_df['TrainSize'] > 1000) | (minimal_test_df['PopulationSize'] > 1000) | (minimal_test_df['Generations'] > 1000)]
    
    feature_cols = ['TrainSize', 'PopulationSize', 'Generations']
    target_col = 'TestRMSE'
    
    result = {
        'train': {
            'X': train_data[feature_cols],
            'y': train_data[target_col].to_numpy(dtype=np.float64)
        }
    }
    
    for dataset in datasets:
        train_subset = train_data_for_eval[train_data_for_eval['Dataset'] == dataset]
        val_subset = val_data[val_data['Dataset'] == dataset]
        test_subset = test_df[test_df['Dataset'] == dataset]
        minimal_test_subset = minimal_test_df[minimal_test_df['Dataset'] == dataset]
        
        result[f'train_{dataset}'] = {
            'X': train_subset[feature_cols],
            'y': train_subset[target_col].to_numpy(dtype=np.float64)
        }
        result[f'val_{dataset}'] = {
            'X': val_subset[feature_cols],
            'y': val_subset[target_col].to_numpy(dtype=np.float64)
        }
        result[f'test_{dataset}'] = {
            'X': test_subset[feature_cols],
            'y': test_subset[target_col].to_numpy(dtype=np.float64)
        }
        result[f'minimal_test_{dataset}'] = {
            'X': minimal_test_subset[feature_cols],
            'y': minimal_test_subset[target_col].to_numpy(dtype=np.float64)
        }
    
    return result


def train_and_evaluate_metamodel(
    fset_id: int,
    seed_index: int,
    val_ratio: float = 0.2,
    scaler_type: str = 'standard',
    model_type: str = 'linear',
    logscaletarget: bool = False
):
    if seed_index < 1 or seed_index > len(RANDOM_SEEDS):
        raise ValueError(f"seed_index must be between 1 and {len(RANDOM_SEEDS)} inclusive.")
    random_state = RANDOM_SEEDS[seed_index - 1]
    
    result = prepare_train_val_test_splits(fset_id, random_state, val_ratio, logscaletarget)
    
    # Apply log10 transformation to features (TrainSize, PopulationSize, Generations) to handle large scale differences
    for key in result.keys():
        X_df = result[key]['X']
        result[key]['X'] = np.log10(X_df.to_numpy(dtype=np.float64))
    
    scaler_map = {
        'standard': StandardScaler(),
        'minmax': MinMaxScaler(),
        'robust': RobustScaler(),
        'none': 'passthrough'
    }
    
    model_map = {
        'linear': LinearRegression(fit_intercept=True),
        'elasticnet': ElasticNetCV(random_state=random_state, l1_ratio=0.5, n_alphas=200, cv=4, max_iter=10000, fit_intercept=True)
    }

    model_map['pysr'] = PySRRegressor(
        niterations=100,
        maxdepth=8,
        maxsize=15,
        binary_operators=["+", "*", "/", "-", "^"],
        unary_operators=["square", "abs", "neg"],
        constraints={'^': (1, 1), 'square': 10},
        complexity_of_operators={'+': 1, '-': 1, '*': 1, '/': 1, '^': 2, 'abs': 1, 'neg': 1, 'square': 2},
        populations=10,
        population_size=1000,
        model_selection="accuracy",
        tournament_selection_n=4,
        crossover_probability=0.3,
        ncycles_per_iteration=10,
        topn=1,
        parsimony=0.0,
        verbosity=0,
        deterministic=True,
        parallelism="serial",
        progress=False,
        random_state=random_state
    )
    
    model_map['rf'] = RandomForestRegressor(random_state=random_state)
    model_map['gb'] = GradientBoostingRegressor(random_state=random_state)


    param_grids = {
        'linear': {},
        'elasticnet': {},
        'pysr': {},
        'rf': {
            'model__n_estimators': [50, 100, 200],
            'model__oob_score': [True, False],
            'model__max_depth': [5, 10],
            'model__max_features': ['sqrt', 'log2', 1.0],
            'model__min_samples_split': [2, 4, 6, 8],
            'model__min_samples_leaf': [1, 2, 4],
            'model__criterion': ['friedman_mse', 'squared_error', 'absolute_error', 'poisson']
        },
        'gb': {
            'model__loss': ['squared_error', 'huber', 'absolute_error', 'quantile'],
            'model__criterion': ['friedman_mse', 'squared_error'],
            'model__max_features': ['sqrt', 'log2', 1.0],
            'model__n_estimators': [50, 100, 200],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [5, 10],
            'model__subsample': [0.8, 0.9, 1.0],
            'model__min_samples_split': [2, 4, 6, 8],
            'model__min_samples_leaf': [1, 2, 4],
            'model__validation_fraction': [0.1, 0.2, 0.3],
            'model__n_iter_no_change': [10, 20, 30],
        }
    }

    pipeline =  Pipeline([
        ('scaler', scaler_map[scaler_type]),
        ('model', model_map[model_type])
    ])
    param_distributions = param_grids[model_type]
    
    cv_strategy = KFold(n_splits=4, shuffle=True, random_state=random_state)
    
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=20,
        cv=cv_strategy,
        scoring=make_scorer(spearman_footrule_tie_invariant_scorer, greater_is_better=True),
        random_state=random_state,
        n_jobs=10,
        refit=True,
    )
    
    search.fit(result['train']['X'], result['train']['y'])
    
    metrics = {}
    
    partition_keys = [k for k in result.keys() if '_' in k]
    
    for key in partition_keys:
        y_true = result[key]['y']
        y_pred = search.predict(result[key]['X'])
        
        sf = spearman_footrule(np.argsort(y_true), np.argsort(y_pred))
        sf_ti = spearman_footrule_tie_invariant(y_true, y_pred) # type: ignore
        
        metrics[key] = {
            'spearman_footrule': float(sf),
            'spearman_footrule_tie_invariant': float(sf_ti)
        }
        
        print(f"{key}:")
        print(f"  Spearman Footrule: {sf:.6f}")
        print(f"  Spearman Footrule (TI): {sf_ti:.6f}")
    
    os.makedirs('meta_models', exist_ok=True)
    
    log_suffix = "_logscale" if logscaletarget else ""
    filename_base = f"fset{fset_id}_seed{seed_index}_val{val_ratio}_scaler{scaler_type}_model{model_type}{log_suffix}"
    
    model_path = f"meta_models/{filename_base}_model.pkl"
    metrics_path = f"meta_models/{filename_base}_metrics.json"
    
    joblib.dump(search, model_path)
    
    with open(metrics_path, 'w') as f:
        json.dump({
            'fset_id': fset_id,
            'seed_index': seed_index,
            'random_state': random_state,
            'val_ratio': val_ratio,
            'scaler_type': scaler_type,
            'model_type': model_type,
            'logscaletarget': logscaletarget,
            'metrics': metrics
        }, f, indent=2)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    
    print(search.best_estimator_.named_steps['model']) # type: ignore
    
    return search, metrics


def benchmark_metamodel_configurations(
    fset_id: int,
    num_repetitions: int,
    val_ratio: float,
):
    """
    Run multiple repetitions of meta-model training with different configurations
    and compute aggregate statistics across repetitions.
    
    Args:
        fset_id: Feature set ID to use
        num_repetitions: Number of repetitions (different seeds) to run
        val_ratio: Validation ratio
    """
    models = ['linear', 'elasticnet', 'pysr', 'rf', 'gb']
    scalers = ['none', 'standard', 'minmax']
    logscaletargets = [False, True]
    # Store results: config -> partition -> metric -> list of values
    results = {}
    
    print(f"\n{'='*80}")
    print(f"BENCHMARKING META-MODEL CONFIGURATIONS")
    print(f"{'='*80}")
    print(f"Feature Set ID: {fset_id}")
    print(f"Repetitions: {num_repetitions}")
    print(f"Val Ratio: {val_ratio}")
    print(f"{'='*80}\n")
    
    # Run all experiments
    total_experiments = len(models) * len(scalers) * len(logscaletargets) * num_repetitions
    current_experiment = 0
    
    for model_type in models:
        for scaler_type in scalers:
            for logscaletarget in logscaletargets:
                config_key = f"{model_type}_{scaler_type}_{logscaletarget}"
                results[config_key] = {}
                
                print(f"\nRunning: Model={model_type}, Scaler={scaler_type}, LOGSCALE={logscaletarget}")
                print(f"-" * 60)
                
                for seed_index in range(1, num_repetitions + 1):
                    current_experiment += 1
                    print(f"  Progress: {current_experiment}/{total_experiments} (seed {seed_index}/{num_repetitions})", end='\r')
                    
                    try:
                        _, metrics = train_and_evaluate_metamodel(
                            fset_id=fset_id,
                            seed_index=seed_index,
                            val_ratio=val_ratio,
                            scaler_type=scaler_type,
                            model_type=model_type,
                            logscaletarget=logscaletarget
                        )
                        
                        # Collect metrics for each partition
                        for partition, partition_metrics in metrics.items():
                            if partition not in results[config_key]:
                                results[config_key][partition] = {
                                    'spearman_footrule': [],
                                    'spearman_footrule_tie_invariant': []
                                }
                            
                            results[config_key][partition]['spearman_footrule'].append(
                                partition_metrics['spearman_footrule']
                            )
                            results[config_key][partition]['spearman_footrule_tie_invariant'].append(
                                partition_metrics['spearman_footrule_tie_invariant']
                            )
                    
                    except Exception as e:
                        print(f"\n  Error at seed {seed_index}: {e}")
                
                print(f"  Progress: {current_experiment}/{total_experiments} - COMPLETED")

    print(f"\n{'='*80}\n")

    return results


def print_meta_formula(seed_index: int, fset_id: int, model_type: str, scaler: str, validation_fraction: float, logscaletarget: bool):
    log_suffix = "_logscale" if logscaletarget else ""
    filename_base = f"fset{fset_id}_seed{seed_index}_val{validation_fraction}_scaler{scaler}_model{model_type}{log_suffix}"
    model_path = f"meta_models/{filename_base}_model.pkl"
    features = ['TrainSize', 'PopulationSize', 'Generations']
    if not os.path.exists(model_path):
        print(f"Model file {model_path} does not exist.")
        return
    model = joblib.load(model_path)
    if 'pysr' in model.best_estimator_.named_steps['model'].__class__.__name__.lower():
        formula = model.best_estimator_.named_steps['model'].sympy() # type: ignore
        for i in range(len(features) - 1, -1, -1):
            formula = formula.subs(Symbol(f'x{i}'), Symbol(features[i]))
        if 'minmax' in scaler:
            features_min_values = model.best_estimator_.named_steps['scaler'].data_min_.tolist()
            features_max_values = model.best_estimator_.named_steps['scaler'].data_max_.tolist()
            for i in range(len(features) - 1, -1, -1):
                min_val = features_min_values[i]
                max_val = features_max_values[i]
                formula = formula.subs(Symbol(features[i]), (Symbol(features[i]) - min_val) / (max_val - min_val))
        #for i in range(len(features) - 1, -1, -1):
        #    formula = formula.subs(Symbol(features[i]), sympy.log(Symbol(features[i]), 10))
        print(f"Best formula for seed {seed_index}, fset {fset_id}, model {model_type}, scaler {scaler}, val fraction {validation_fraction}, logscale {logscaletarget}:")
        print(sympy.simplify(formula))
    elif 'linear' in model.best_estimator_.named_steps['model'].__class__.__name__.lower() or 'elasticnet' in model.best_estimator_.named_steps['model'].__class__.__name__.lower():
        coefs = model.best_estimator_.named_steps['model'].coef_ # type: ignore
        intercept = model.best_estimator_.named_steps['model'].intercept_ # type: ignore
        formula_parts = [f"{coef:.4f} * {feature}" for coef, feature in zip(coefs, features)]
        formula = sympy.sympify(" + ".join(formula_parts) + f" + {intercept:.4f}")
        if 'minmax' in scaler:
            features_min_values = model.best_estimator_.named_steps['scaler'].data_min_.tolist()
            features_max_values = model.best_estimator_.named_steps['scaler'].data_max_.tolist()
            for i in range(len(features) - 1, -1, -1):
                min_val = features_min_values[i]
                max_val = features_max_values[i]
                formula = formula.subs(Symbol(features[i]), (Symbol(features[i]) - min_val) / (max_val - min_val))
        #for i in range(len(features) - 1, -1, -1):
        #    formula = formula.subs(Symbol(features[i]), sympy.log(Symbol(features[i]), 10))
        print(f"Best linear formula for seed {seed_index}, fset {fset_id}, model {model_type}, scaler {scaler}, val fraction {validation_fraction}, logscale {logscaletarget}:")
        print(sympy.simplify(formula))
    else:
        print(f"Model for seed {seed_index}, fset {fset_id}, model {model_type}, scaler {scaler}, val fraction {validation_fraction}, logscale {logscaletarget} is not a symbolic regression model.")

# =====================================
# Plots
# =====================================

def meta_models_spearman_boxplot(path: str, scaler_type: str, logscaletarget: bool):
    # path points to meta_model_benchmark_results.json, which contains the results of benchmark_metamodel_configurations function, and we want to create a boxplot for the spearman footrule tie invariant metric across different models and partitions.
    with open(path, 'r') as f:
        data = json.load(f)
    
    partitions = ['train', 'val', 'test', 'minimal_test']
    datasets = ['1196_BNG_pharynx', '1191_BNG_pbc', '1595_poker']
    model_alias = {
        "linear": r'Linear Regression',
        "elasticnet": r'Elastic Net',
        "pysr": r'Symbolic Regression',
        "rf": r'Random Forest',
        "gb": r'Gradient Boosting',
    }
    
    # Prepare data for seaborn boxplot
    records = {k: {"Partition": [], "Model": [], r"\spearmanFootrule": []} for k in datasets}
    
    for config_key in data:
        model_type, scaler_type_config, logscaletarget_config = config_key.split('_')
        if scaler_type_config != scaler_type or logscaletarget_config != str(logscaletarget):
            continue
        model_name = model_alias[model_type]
        
        for partition in partitions:
            for dataset in datasets:
                values = data[config_key][partition + '_' + dataset]['spearman_footrule_tie_invariant']
                records[dataset]["Partition"].extend([partition.replace('_', ' ').capitalize()] * len(values))
                records[dataset]["Model"].extend([model_name] * len(values))
                records[dataset][r"\spearmanFootrule"].extend(values)


    significance_dict = {}
    for dataset in datasets:
        # Format: {Data Partition: {Model: [values]}}
        stat_test_data = {}
        df = pd.DataFrame(records[dataset])
        for partition in df['Partition'].unique():
            stat_test_data[partition] = {}
            partition_df = df[df['Partition'] == partition]
            for model in partition_df['Model'].unique():
                model_values = partition_df[partition_df['Model'] == model][r"\spearmanFootrule"].tolist()
                stat_test_data[partition][model] = model_values
        
        # Compute statistical significance for each data partition group
        significance_dict[dataset] = {}
        
        for partition in stat_test_data:
            model_data = stat_test_data[partition]
            
            if len(model_data) > 1:
                hb_results, mwu_results = perform_mannwhitneyu_holm_bonferroni(
                    model_data, 
                    alternative='less', 
                    alpha=0.05
                )

                if not is_kruskalwallis_passed(model_data, alpha=0.05):
                    # If Kruskal-Wallis is not significant, ignore all pairwise results
                    hb_results = {key: False for key in hb_results}
                    mwu_results = {key: {other_key: False for other_key in mwu_results[key]} for key in mwu_results}
                
                significance_dict[dataset][partition] = {
                    'holm_bonferroni': hb_results,
                    'mann_whitney': mwu_results
                }
    
    
    plot = meta_models_spearman_boxplot_callback(records, significance_dict)
    plot.savefig(f'img/meta_model_boxplot_{scaler_type}_{logscaletarget}.png', dpi=800)
    plot.savefig(f'img/meta_model_boxplot_{scaler_type}_{logscaletarget}.pdf', dpi=800)
    plt.clf()
    plt.cla()
    plt.close()
    

def meta_models_spearman_boxplot_callback(records: dict[str, dict[str, list]], significance_dict: dict[str, dict[str, dict[str, bool]]]):
    datasets = ['1196_BNG_pharynx', '1191_BNG_pbc', '1595_poker']
    dataset_alias = {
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
    model_palette = {
        r'Linear Regression': '#d7191c',  
        r'Elastic Net': '#fdae61',        
        r'Symbolic Regression': '#ffffbf', 
        r'Random Forest': '#abd9e9',
        r'Gradient Boosting': '#2c7bb6'
    }
    figsize = (15, 10)
    fig, ax = plt.subplots(len(datasets), 1, figsize=figsize, layout='constrained', squeeze=False)
    j = 0
    for i, dataset in enumerate(datasets):
        df = pd.DataFrame(records[dataset])
        
        # Grid and ticks
        ax[i, 0].grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
        ax[i, 0].tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)
        
        sns.boxplot(x="Partition", y=r"\spearmanFootrule", hue="Model", data=df, ax=ax[i, 0], palette=model_palette,
                    legend=i == 0, log_scale=None, fliersize=0.0, showfliers=False)
        
        # increase thickness of median and quartile lines and also of the box edges
        for line in ax[i, 0].artists + ax[i, 0].lines:
            line.set_linewidth(1.8)
            line.set_color('black')
        
        if i == len(datasets) - 1:
            ax[i, 0].set_xlabel("Data Partition", fontsize=20)
        else:
            ax[i, 0].set_xlabel("")
            ax[i, 0].tick_params(labelbottom=False)
            ax[i, 0].set_xticklabels([])
            
        ax[i, 0].set_ylabel(r"\spearmanFootrule", fontsize=20)
        ax[i, 0].set_ylim(-0.1, 0.7)
        ax[i, 0].set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        
        axtwin = ax[i, 0].twinx()
        axtwin.set_ylabel(dataset_alias[dataset], rotation=270, labelpad=20, fontsize=20)
        axtwin.yaxis.set_label_position("right")
        # Hide left labels on the twin axis; show ticks on the right only
        axtwin.tick_params(labelleft=False)
        # Remove y-ticks on the twin axis instead of setting empty ticklabels (avoids matplotlib warnings)
        axtwin.set_yticks([])
        axtwin.yaxis.tick_right()
        
        # Add significance annotations
        try:
            signif = significance_dict.get(dataset, {})
            
            cx_mut_values = list(dict.fromkeys(df['Partition'].tolist()))
            popgen_values = list(dict.fromkeys(df['Model'].tolist()))
            
            n_cx_mut = len(cx_mut_values)
            n_popgen = len(popgen_values)
            
            if n_popgen > 0:
                xticks = np.arange(n_cx_mut)
                box_total_width = 0.8
                single_width = box_total_width / n_popgen
                
                for cx_mut_idx, cx_mut_key in enumerate(cx_mut_values):
                    if cx_mut_key not in signif:
                        continue
                    
                    hb_results = signif[cx_mut_key].get('holm_bonferroni', {})
                    mwu_results = signif[cx_mut_key].get('mann_whitney', {})
                    
                    for popgen_idx, popgen_key in enumerate(popgen_values):
                        # Check for dagger (Holm-Bonferroni: better than all)
                        has_dagger = hb_results.get(popgen_key, False) # type: ignore
                        
                        # Check for asterisk (Mann-Whitney-U: better than at least one)
                        has_asterisk = False
                        if popgen_key in mwu_results:
                            for other_popgen, is_significant in mwu_results[popgen_key].items(): # type: ignore
                                if other_popgen != popgen_key and is_significant:
                                    has_asterisk = True
                                    break
                        
                        # Position for annotation
                        offset = (popgen_idx - (n_popgen - 1) / 2.0) * single_width
                        x_data = float(xticks[cx_mut_idx] + offset)
                        
                        # Prepare annotation text
                        annotation_text = ''
                        if has_dagger:
                            annotation_text = r'$\dagger$'
                        elif has_asterisk:
                            annotation_text = r'$*$'
                        
                        if annotation_text:
                            try:
                                # Place at fixed vertical position
                                x_disp, _ = ax[i, j].transData.transform((x_data, 0))
                                x_axes = ax[i, j].transAxes.inverted().transform((x_disp, 0))[0]
                                y_axes_fixed = 0.08
                                
                                ax[i, j].text(
                                    x_axes, y_axes_fixed, annotation_text, 
                                    transform=ax[i, j].transAxes,
                                    ha='center', va='center', 
                                    fontsize=28, 
                                    color='black', 
                                    fontweight='bold',
                                    clip_on=False
                                )
                            except Exception:
                                # Fallback: use data coordinates
                                y0, y1 = ax[i, j].get_ylim()
                                yrange = max((y1 - y0), 1e-6)
                                y_coord = y0 + 0.05 * yrange
                                
                                ax[i, j].text(
                                    x_data, y_coord, annotation_text, 
                                    ha='center', va='bottom', 
                                    fontsize=28, 
                                    color='black',
                                    fontweight='bold',
                                    clip_on=False
                                )
        except Exception as e:
            print(f"Warning: Could not add significance annotations for dataset={dataset}: {e}")
    
    return fig


def function_set_boxplot(csv_data_all_results: pd.DataFrame):
    fset_alias = {
        "sum,sub,mul,div": r'\fsetId{1}',
        "sum,sub,mul,div,pow": r'\fsetId{2}',
        "sum,sub,mul,div,sin,cos,log": r'\fsetId{3}',
        "sum,sub,mul,div,square,cube,sqrt": r'\fsetId{4}',
        "sum,sub,mul,div,tanh": r'\fsetId{5}',
    }
    #train_df = csv_data_all_results[(csv_data_all_results['SeedIndex'] >= 1) & (csv_data_all_results['SeedIndex'] <= 20) & (csv_data_all_results['TrainSize'] <= 1000) & (csv_data_all_results['PopulationSize'] <= 1000) & (csv_data_all_results['Generations'] <= 1000)].copy()
    train_df = csv_data_all_results[(csv_data_all_results['SeedIndex'] >= 21) & (csv_data_all_results['SeedIndex'] <= 30)].copy()   
    # Drop SeedIndex
    train_df = train_df.drop(columns=['SeedIndex'])
    # Create a new column with the function set ID extracted from the Fset column
    train_df['Function Set'] = train_df['Fset'].apply(lambda x: fset_alias[x.replace('_', ',')])
    # Drop Fset
    train_df = train_df.drop(columns=['Fset'])
    test_df = train_df.copy()
    train_df['Dataset Split'] = 'Train'
    test_df['Dataset Split'] = 'Test'
    train_df['RMSE'] = train_df['TrainRMSE']
    test_df['RMSE'] = test_df['TestRMSE']
    # Drop TrainRMSE and TestRMSE
    train_df = train_df.drop(columns=['TrainRMSE', 'TestRMSE', 'TrainSize', 'PopulationSize', 'Generations'])
    test_df = test_df.drop(columns=['TrainRMSE', 'TestRMSE', 'TrainSize', 'PopulationSize', 'Generations'])
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    
    boxplot_data = {}
    
    for dataset_name in combined_df['Dataset'].unique():
        dataset_df = combined_df[combined_df['Dataset'] == dataset_name].copy()
        boxplot_data[dataset_name] = dataset_df
    
    marked_models = {}
    holm_marked_models = {}
    
    for dataset_name in boxplot_data:
        dataset_df = combined_df[(combined_df['Dataset'] == dataset_name) & (combined_df['Dataset Split'] == 'Test')]
        # Perform pairwise Mann-Whitney U tests between function sets
        function_sets = dataset_df['Function Set'].unique()
        function_sets_rmse_values = {function_set: dataset_df[dataset_df['Function Set'] == function_set]['RMSE'].values.tolist() for function_set in function_sets}
        kw_passed = is_kruskalwallis_passed(function_sets_rmse_values)
        holm, mann = perform_mannwhitneyu_holm_bonferroni(function_sets_rmse_values, alternative='less')
        holm_marked_models[dataset_name] = None
        for key in holm:
            if holm[key] and kw_passed:
                key_model_string = key
                holm_marked_models[dataset_name] = key_model_string
                break
        marked_models[dataset_name] = {}
        for model in function_sets:
            model_string = model

            marked_models[dataset_name][model_string] = False
            if holm[model] and kw_passed:
                marked_models[dataset_name][model_string] = True
            else:
                temp = mann[model]
                for key in temp:
                    if temp[key] and kw_passed:
                        marked_models[dataset_name][model_string] = True
                        break
        
    plot = function_set_boxplot_callback(boxplot_data, marked_models, holm_marked_models)
    plot.savefig('img/function_set_boxplot.png', dpi=800)
    plot.savefig('img/function_set_boxplot.pdf', dpi=800)
    plt.clf()
    plt.cla()
    plt.close()


def function_set_boxplot_callback(boxplot_data: dict[str, pd.DataFrame], marked_models: dict[str, dict[str, bool]], holm_marked_models: dict[str, str]):
    datasets = ['1196_BNG_pharynx', '1191_BNG_pbc', '1595_poker']
    dataset_alias = {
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
    model_palette = {
        r'Train': '#1b9e77',  
        r'Test': '#d95f02',
    }
    figsize = (15, 10)
    fig, ax = plt.subplots(len(datasets), 1, figsize=figsize, layout='constrained', squeeze=False)
    
    for i, dataset in enumerate(datasets):
        df = boxplot_data[dataset]
        
        # Grid and ticks
        ax[i, 0].grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
        ax[i, 0].tick_params(axis='both', which='both', reset=False, bottom=False, top=False, left=False, right=False)
        
        sns.boxplot(x="Function Set", y="RMSE", hue="Dataset Split", data=df, ax=ax[i, 0], palette=model_palette,
                    legend=i == 0, log_scale=None, fliersize=0.0, showfliers=False)
        
        # increase thickness of median and quartile lines and also of the box edges
        for line in ax[i, 0].artists + ax[i, 0].lines:
            line.set_linewidth(1.8)
            line.set_color('black')
        
        if i == len(datasets) - 1:
            ax[i, 0].set_xlabel("Function Set", fontsize=20)
        else:
            ax[i, 0].set_xlabel("")
            ax[i, 0].tick_params(labelbottom=False)
            ax[i, 0].set_xticklabels([])
            
        ax[i, 0].set_ylabel("RMSE", fontsize=20)
        #ax[i, 0].set_ylim(0.0, 0.7)
        #ax[i, 0].set_yticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        
        axtwin = ax[i, 0].twinx()
        axtwin.set_ylabel(dataset_alias[dataset], rotation=270, labelpad=20, fontsize=20)
        axtwin.yaxis.set_label_position("right")
        # Hide left labels on the twin axis; show ticks on the right only
        axtwin.tick_params(labelleft=False)
        # Remove y-ticks on the twin axis instead of setting empty ticklabels (avoids matplotlib warnings)
        axtwin.set_yticks([])
        axtwin.yaxis.tick_right()
        
        # Annotate stars for marked models
        ymin, _ = ax[i, 0].get_ylim()
        star_y = ymin + (0.027 * (ax[i, 0].get_ylim()[1] - ymin))  # a bit below ymin

        # Determine tick positions and labels robustly (works even if labels are hidden)
        tick_positions = ax[i, 0].get_xticks()
        tick_texts = [t.get_text() for t in ax[i, 0].get_xticklabels()]
        # If labels are empty (hidden), fallback to model names from the data preserving order
        if not any(lbl.strip() for lbl in tick_texts):
            try:
                tick_labels = list(pd.unique(df['Function Set']))
            except Exception:
                # Fallback to numeric positions if something goes wrong
                tick_labels = [str(int(i)) for i in range(len(tick_positions))]
        else:
            tick_labels = tick_texts

        increment_y = {"1196_BNG_pharynx": 100, "1191_BNG_pbc": 300, "1595_poker": 0.2}

        increment_y_star = {"1196_BNG_pharynx": 50, "1191_BNG_pbc": 400, "1595_poker": 0.1}

        # Use positions (not just indices) so text is placed correctly even when labels are hidden
        for pos, model_label in zip(tick_positions, tick_labels):
            for key in marked_models[dataset]:
                # Check if this label corresponds to this key
                if model_label == key:
                    if holm_marked_models[dataset] == key:
                        ax[i, 0].text(
                            # put 1.5 instead of 0.5 in case of black box and sincrotrone to avoid overlapping with x-axis
                            pos, star_y + increment_y.get(dataset) + increment_y_star.get(dataset), r"\textbf{$\star$}",
                            ha='center', va='top', fontsize=25, color='black', clip_on=False
                        )
                        break
                    else:
                        if marked_models[dataset][key]:
                            ax[i, 0].text(
                                pos, star_y + increment_y.get(dataset), r"\textbf{*}",
                                ha='center', va='top', fontsize=25, color='black', clip_on=False
                            )
                            break
    
    return fig
    
    

def heatmap(data, dataset, fset_list, size_list, pop_list, gens_list, start_seed_ind, end_seed_ind, take_last_n_seeds=None, combined=False):
    data = data[dataset]
    pop_list = sorted(pop_list, reverse=True)
    gens_list = sorted(gens_list, reverse=False)

    temp = []
    for metric in ['train_rmse', 'test_rmse']:
        for fset in fset_list:
            for size in size_list:
                for pop in pop_list:
                    for gens in gens_list:
                        if take_last_n_seeds is not None:
                            values = [val for val in data[fset][str(size)][str(pop)][str(gens)][metric][-take_last_n_seeds:] if val < 1e+100]
                        else:
                            values = [val for val in data[fset][str(size)][str(pop)][str(gens)][metric][start_seed_ind:end_seed_ind + 1] if val < 1e+100]
                        if values:
                            temp.extend(values)

    max_value = max(temp) + float(np.percentile(temp, 1))
    
    plot_data = {metric: {} for metric in ['train_rmse', 'test_rmse']}
    all_values = []
    for metric in ['train_rmse', 'test_rmse']:
        for fset in fset_list:
            plot_data[metric][fset] = {}
            for size in size_list:
                plot_data[metric][fset][size] = [[float(np.nan) for j, gens in enumerate(gens_list)] for i, pop in enumerate(pop_list)]
                for i, pop in enumerate(pop_list):
                    for j, gens in enumerate(gens_list):
                        if take_last_n_seeds is not None:
                            values = [val if val < 1e+100 else max_value for val in data[fset][str(size)][str(pop)][str(gens)][metric][-take_last_n_seeds:]]
                        else:
                            values = [val if val < 1e+100 else max_value for val in data[fset][str(size)][str(pop)][str(gens)][metric][start_seed_ind:end_seed_ind + 1]]
                        # if not values:
                        #     plot_data[metric][fset][size][i][j] = float('nan')
                        #     continue
                        raw_med = statistics.median(values)
                        if raw_med < 1e-100:
                            raw_med = 1e-100
                        med = math.log10(raw_med)
                        all_values.append(med)
                        plot_data[metric][fset][size][i][j] = med
                plot_data[metric][fset][size] = np.array(plot_data[metric][fset][size])
    
    vmin, vmax = min(all_values), max(all_values)
    
    if combined:
        plot = heatmap_callback(plot_data, 'combined', dataset, fset_list, size_list, pop_list, gens_list, vmin, vmax, combined=True)
        plot.savefig(f'img/heatmap_{dataset}_combined.png', dpi=800)
        plot.savefig(f'img/heatmap_{dataset}_combined.pdf', dpi=800)
        plt.clf()
        plt.cla()
        plt.close()
    else:
        if len(fset_list) > 1:
            for metric in ['train_rmse', 'test_rmse']:
                plot = heatmap_callback(plot_data, metric, dataset, fset_list, size_list, pop_list, gens_list, vmin, vmax, combined=False)
                
                plot.savefig(f'img/heatmap_{dataset}_{metric}.png', dpi=800)
                plot.savefig(f'img/heatmap_{dataset}_{metric}.pdf', dpi=800)
                plt.clf()
                plt.cla()
                plt.close()
        else:
            plot = heatmap_callback(plot_data, metric, dataset, fset_list, size_list, pop_list, gens_list, vmin, vmax, combined=False)
            
            plot.savefig(f'img/heatmap_{dataset}_one_fset.png', dpi=800)
            plot.savefig(f'img/heatmap_{dataset}_one_fset.pdf', dpi=800)
            plt.clf()
            plt.cla()
            plt.close()
    
    return vmin, vmax


def heatmap_callback(plot_data, metric, dataset, fset_list, size_list, pop_list, gens_list, vmin, vmax, combined=False):
    dataset_alias = {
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
    fset_alias = {
        "sum,sub,mul,div": r'\fsetId{1}',
        "sum,sub,mul,div,pow": r'\fsetId{2}',
        "sum,sub,mul,div,sin,cos,log": r'\fsetId{3}',
        "sum,sub,mul,div,square,cube,sqrt": r'\fsetId{4}',
        "sum,sub,mul,div,tanh": r'\fsetId{5}',
    }
    plot_both_train_test = len(fset_list) == 1
    n, m = len(fset_list) if not plot_both_train_test else 2, len(size_list)
    fig = plt.figure(figsize=(12, 10 if not plot_both_train_test else 5), layout='constrained')
    gs = fig.add_gridspec(n, m + 1, width_ratios=[1] * m + [0.05])
    
    ax = []
    for i in range(n):
        ax_row = []
        for j in range(m):
            ax_row.append(fig.add_subplot(gs[i, j]))
        ax.append(ax_row)
    
    # Create colorbar axis spanning all rows in the last column
    cbar_ax = fig.add_subplot(gs[:, -1])
    
    # plt.subplots_adjust(hspace=0.04, wspace=0.04)
    # Add a bit more white space on the left with constrained layout
    # rect = [left, bottom, right, top] in figure coordinates
    fig.get_layout_engine().set(w_pad=4/72, h_pad=4/72, hspace=0.05, wspace=0.05) # type: ignore
    
    palette_name = 'turbo' 
    cmap = plt.get_cmap(palette_name)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    metrics = ['train_rmse', 'test_rmse']
    for i in range(n):
        for j in range(m):
            if combined:
                # Create combined visualization with train in upper-right and test in lower-left
                train_data = plot_data['train_rmse'][fset_list[i]][size_list[j]]
                test_data = plot_data['test_rmse'][fset_list[i]][size_list[j]]
                
                n_rows, n_cols = train_data.shape
                
                # Draw each cell as two triangles
                for row in range(n_rows):
                    for col in range(n_cols):
                        # Lower-left triangle for test RMSE
                        test_val = test_data[row, col]
                        if not np.isnan(test_val):
                            test_color = cmap(norm(test_val))
                            triangle_test = plt.Polygon( # type: ignore
                                [[col, row], [col + 1, row + 1], [col, row + 1]],
                                facecolor=test_color, edgecolor='gray', linewidth=0.25, linestyle='--'
                            )
                            ax[i][j].add_patch(triangle_test)
                        
                        # Upper-right triangle for train RMSE
                        train_val = train_data[row, col]
                        if not np.isnan(train_val):
                            train_color = cmap(norm(train_val))
                            triangle_train = plt.Polygon( # type: ignore
                                [[col, row], [col + 1, row], [col + 1, row + 1]],
                                facecolor=train_color, edgecolor='gray', linewidth=0.25, linestyle='--'
                            )
                            ax[i][j].add_patch(triangle_train)
                
                # Set limits and invert y-axis to match heatmap orientation
                ax[i][j].set_xlim(0, n_cols)
                ax[i][j].set_ylim(n_rows, 0)
                ax[i][j].set_aspect('equal')
            else:
                if not plot_both_train_test:
                    # Standard single-metric heatmap
                    sns.heatmap(plot_data[metric][fset_list[i]][size_list[j]], ax=ax[i][j], vmin=vmin, vmax=vmax, cmap=palette_name, cbar=False, 
                            linewidths=0.25, linecolor='gray', linestyle='--')
                else:
                    # If only one function set, plot both train and test heatmaps side by side
                    sns.heatmap(plot_data[metrics[i]][fset_list[0]][size_list[j]], ax=ax[i][j], vmin=vmin, vmax=vmax, cmap=palette_name, cbar=False, 
                            linewidths=0.25, linecolor='gray', linestyle='--')

            ax[i][j].tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False)

            if i == n - 1:
                ax[i][j].set_xlabel('Generations', fontsize=14)
                ax[i][j].set_xticks(np.arange(len(gens_list)) + 0.5)
                ax[i][j].set_xticklabels(gens_list, rotation=45, ha='right', fontsize=12)
                if i == 0:
                    ax[i][j].set_title(f"Size {size_list[j]}", fontsize=16)
            else:
                # ax[i][j].grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
                ax[i][j].tick_params(labelbottom=False)
                ax[i][j].set_xticklabels([])
                if i == 0:
                    ax[i][j].set_title(f"Size {size_list[j]}", fontsize=16)

            if j == 0:
                ax[i][j].set_ylabel('Population', labelpad=10, fontsize=14)
                ax[i][j].set_yticks(np.arange(len(pop_list)) + 0.5)
                ax[i][j].set_yticklabels(pop_list, rotation=0, fontsize=12)
            else:
                # ax[i][j].grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
                ax[i][j].tick_params(labelleft=False)
                ax[i][j].set_yticklabels([])
                if j == m - 1:
                    # axttt = ax[i][j].twinx()
                    if not plot_both_train_test:
                        ax[i][j].set_ylabel(fset_alias.get(fset_list[i], fset_list[i]), rotation=270, labelpad=14, fontsize=14)
                    else:
                        ax[i][j].set_ylabel(metrics[i].upper().replace('_', ' ').replace('RMSE', '').replace(' ', ''), rotation=270, labelpad=14, fontsize=14)
                    ax[i][j].yaxis.set_label_position("right")
                    ax[i][j].tick_params(labelleft=False)
                    ax[i][j].set_yticklabels([])
                    # ax[i][j].yaxis.tick_right()

            # ax[i][j].grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)

    # Add colorbar to the last column
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax, orientation='vertical')
    cb.set_label(r'$\log_{10}(\text{RMSE})$', fontsize=18, rotation=270, labelpad=25)

    if combined:
        fig.suptitle(f"Heatmap of median RMSE (train=upper-right, test=lower-left) for {dataset_alias.get(dataset, dataset)}", fontsize=20)
    else:
        if not plot_both_train_test:
            fig.suptitle(f"Heatmap of median {metric.replace('_', ' ').replace('rmse', 'RMSE')} for {dataset_alias.get(dataset, dataset)}", fontsize=20)
        else:
            fig.suptitle(f"Heatmap of median RMSE for {dataset_alias.get(dataset, dataset)}", fontsize=20)
    return fig


def create_legend(label_color_dict, title=None):
    plot = create_legend_callback(label_color_dict, title)
    plot.savefig(f'img/legend.png', dpi=800)
    plot.savefig(f'img/legend.pdf', dpi=800)
    plt.clf()
    plt.cla()
    plt.close()


def create_legend_callback(label_color_dict, title=None):
    """
    Create a legend from a dictionary of labels and colors.

    Parameters:
    - label_color_dict: dict
        Dictionary where keys are labels and values are colors.
    - ax: matplotlib.axes.Axes, optional
        The axis to which the legend will be added. If None, uses the current axis.
    - loc: str, optional
        Location of the legend (default: 'upper right').
    - title: str, optional
        Title of the legend.
    """
    plt.tight_layout(pad=0)
    fig, ax = plt.subplots(figsize=(6, 1))  # Small figure with only the legend
    fig.set_size_inches(5.0, 0.3)
    ax.axis("off")  # Hide axes

    # Create legend handles
    handles = [plt.Line2D([0], [0], color=color, lw=4, label=label) for label, color in label_color_dict.items()] # type: ignore

    # Create and center the legend
    ax.legend(
        handles=handles,
        loc="center",
        title=title,
        ncol=len(label_color_dict),  # Arrange items in one row
        frameon=False  # Remove box around legend
    )
    return fig

def make_colorbar(vmin, vmax):
    plot = my_callback_colorbar(vmin, vmax)
    plot.savefig(f'img/colorbar.png', dpi=800)
    plot.savefig(f'img/colorbar.pdf', dpi=800)
    plt.clf()
    plt.cla()
    plt.close()

def my_callback_colorbar(vmin, vmax):
    fig, ax = plt.subplots(figsize=(1.1, 10), layout='constrained')
    #fig.subplots_adjust(bottom=0.5)
    # Add a bit more white space on the left with constrained layout
    # rect = [left, bottom, right, top] in figure coordinates
    fig.get_layout_engine().set(w_pad=4/72, h_pad=4/72, hspace=0.05, wspace=0.05, rect=[0.01, 0, 0.95, 1]) # type: ignore

    palette_name = 'turbo'
    cmap = plt.get_cmap(palette_name)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    cb = colorbar.ColorbarBase(ax, cmap=cmap, norm=norm, orientation='vertical')
    cb.set_label(r'RMSE', fontsize=18, rotation=270, labelpad=15)
    return fig



# =====================================
# Tables
# =====================================



# =====================================
# Main
# =====================================

def main():
    results_folder = '../results/'
    persist = True

    seed_indexes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
    dataset_names = ["1595_poker", "1191_BNG_pbc", "1196_BNG_pharynx"]
    extra_datasets = ["215_2dplanes", "344_mv", "564_fried", "1193_BNG_lowbwt", "537_houses", "1199_BNG_echoMonths"]
    fset_list = ["sum,sub,mul,div", "sum,sub,mul,div,pow", "sum,sub,mul,div,sin,cos,log", "sum,sub,mul,div,square,cube,sqrt", "sum,sub,mul,div,tanh"]
    size_list = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    pop_list = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    gens_list = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]

    #aggregated_results = aggregate_results_files(dataset_names, fset_list, size_list, pop_list, gens_list, seed_indexes, persist=persist, ignore_missing=True)
    #aggregated_results = add_to_aggregate_results_files(aggregated_results, extra_datasets, ["sum,sub,mul,div"], [50, 100, 200, 500], [50, 100, 200, 500], [50, 100, 200, 500], list(range(21, 30 + 1)), persist=persist, ignore_missing=True)
    with open('aggregated_results.json', 'r') as f:
        data = json.load(f)
    
    #df = from_data_to_csv(data)
    df = pd.read_csv('all_results.csv', delimiter=',', header=0)
    #separate_train_test_for_fset(df, "sum,sub,mul,div")
    
    for dataset in dataset_names:
        vmin, vmax = heatmap(data, dataset, fset_list, size_list=[50, 100, 500, 1000, 5000], pop_list=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000], gens_list=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000], start_seed_ind=20, end_seed_ind=29, take_last_n_seeds=10, combined=False)
        vmin, vmax = heatmap(data, dataset, [fset_list[0]], size_list=[50, 100, 500, 1000, 5000], pop_list=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000], gens_list=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000], start_seed_ind=20, end_seed_ind=29, take_last_n_seeds=10, combined=False)
    function_set_boxplot(df)
    
    #train_and_evaluate_metamodel(fset_id=1, seed_index=1, val_ratio=0.2, scaler_type='none', model_type='pysr')
    #res = benchmark_metamodel_configurations(fset_id=1, num_repetitions=30, val_ratio=0.2)
    #with open('meta_model_benchmark_results.json', 'w') as f:
    #    json.dump(res, f, indent=4)
    
    #for scaler_type in ['none', 'standard', 'minmax']:
    #    for logscaletarget in [False, True]:
    #        meta_models_spearman_boxplot('meta_model_benchmark_results.json', scaler_type=scaler_type, logscaletarget=logscaletarget)

    #print_meta_formula(seed_index=5, fset_id=1, model_type="linear", scaler="none", validation_fraction=0.2, logscaletarget=True)


if __name__ == "__main__":
    main()
