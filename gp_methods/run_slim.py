import pandas as pd
import numpy as np
import torch
from slim_gsgp.main_slim import slim
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from itertools import product
from multiprocessing import cpu_count

# Configuration
SEED_INDEXES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
DATASET_NAMES = ["1595_poker", "1191_BNG_pbc", "1196_BNG_pharynx", "215_2dplanes", "344_mv", "564_fried", "1193_BNG_lowbwt", "537_houses", "1199_BNG_echoMonths"]
#FSET_LIST = ["sum,sub,mul,div", "sum,sub,mul,div,pow", "sum,sub,mul,div,sin,cos,log", "sum,sub,mul,div,square,cube,sqrt", "sum,sub,mul,div,tanh"]
FSET_LIST = ["sum,sub,mul,div"]
SIZE_LIST = [50, 100, 200, 500]
POP_LIST = [50, 100, 200, 500]
GENS_LIST = [50, 100, 200, 500]

DATASET_CONFIG = {
    "1595_poker": {"n_features": 25, "target_col": 25, "test_size": 500_000},
    "1191_BNG_pbc": {"n_features": 23, "target_col": 23, "test_size": 500_000},
    "1196_BNG_pharynx": {"n_features": 20, "target_col": 20, "test_size": 500_000},
    "215_2dplanes": {"n_features": 29, "target_col": 29, "test_size": 10_000},
    "344_mv": {"n_features": 12, "target_col": 12, "test_size": 10_000},
    "564_fried": {"n_features": 10, "target_col": 10, "test_size": 10_000},
    "1193_BNG_lowbwt": {"n_features": 14, "target_col": 14, "test_size": 10_000},
    "537_houses": {"n_features": 8, "target_col": 8, "test_size": 10_000},
    "1199_BNG_echoMonths": {"n_features": 9, "target_col": 9, "test_size": 10_000},
}

def load_random_seed(seed_index):
    with open('../random_seeds.txt', 'r') as f:
        seeds = [int(line.strip()) for line in f]
    return seeds[seed_index - 1]

def map_function_set(fset_str):
    """Map generic fset string to slim_gsgp function name list."""
    mapping = {
        'sum': 'add',
        'sub': 'subtract',
        'mul': 'multiply',
        'div': 'divide',
        # sin, cos, log, sqrt, pow, tanh are not in slim_gsgp default config
    }
    funcs = fset_str.split(',')
    return list(dict.fromkeys([mapping[f] for f in funcs if f in mapping]))

def run_single_experiment(params):
    seed_idx, dataset, fset_str, train_size, pop_size, num_gens = params

    try:
        import warnings
        warnings.filterwarnings('ignore')

        seed = load_random_seed(seed_idx)
        torch.manual_seed(seed)
        config = DATASET_CONFIG[dataset]

        # Load data
        train_path = f'../datasets/{dataset}_train_seed{seed_idx}.csv'
        df = pd.read_csv(train_path)
        # Take the first train_size rows for training and the last config['test_size'] rows for testing
        train_df = df.iloc[:train_size].copy()
        test_df = df.iloc[-config['test_size']:].copy()

        X_train_np = train_df.iloc[:, :config['n_features']].values
        y_train_np = train_df.iloc[:, config['target_col']].values
        X_test_np = test_df.iloc[:, :config['n_features']].values
        y_test_np = test_df.iloc[:, config['target_col']].values

        # Convert to float32 torch tensors (required by slim_gsgp)
        X_train_t = torch.tensor(X_train_np, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_np, dtype=torch.float32)
        X_test_t = torch.tensor(X_test_np, dtype=torch.float32)
        y_test_t = torch.tensor(y_test_np, dtype=torch.float32)

        tree_functions = map_function_set(fset_str)

        # Run SLIM — all parameters set explicitly
        # SLIM has no crossover operator; variation is entirely mutation-based
        # max_depth must be >= init_depth + 6 (library constraint); with init_depth=4: min is 10
        best = slim(
            X_train=X_train_t,
            y_train=y_train_t,
            X_test=None,                             # no test eval during evolution
            y_test=None,
            dataset_name=f'{dataset}_s{seed_idx}',
            slim_version='SLIM+SIG2',                # default SLIM variant
            pop_size=pop_size,
            n_iter=num_gens,
            elitism=True,
            n_elites=1,
            init_depth=4,                            # matches init_depth=(1,4) in other scripts
            ms_lower=0,                              # mutation step lower bound (default)
            ms_upper=1,                              # mutation step upper bound (default)
            p_inflate=0.3,                           # inflate mutation probability (as requested)
            log_path=None,                     # discard library log output
            seed=seed,
            log_level=0,                             # minimal logging
            verbose=0,                               # no console output
            reconstruct=True,                        # store structure for predict() (default)
            fitness_function='mse',                  # matches other scripts' MSE metric
            initializer='rhh',                       # ramped half-and-half (matches others)
            minimization=True,
            prob_const=0.2,                          # prob of constant vs terminal (default)
            tree_functions=tree_functions,
            tree_constants=[-1.0, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],  # default constants
            copy_parent=True,                        # copy parent if mutation is impossible (default)
            max_depth=10,                            # min allowed given init_depth=4 (4+6=10)
            n_jobs=1,                                # process-level parallelism
            tournament_size=2,                       # matches other scripts
            test_elite=False,                        # skip per-generation test evaluation
        )

        # Predictions — predict() returns a torch.Tensor
        y_train_pred = best.predict(X_train_t)
        y_test_pred = best.predict(X_test_t)

        # if return scalar, broadcast it to array of same shape as y_train/y_test
        if isinstance(y_train_pred, (float, int)):
            y_train_pred = np.full(y_train_np.shape, y_train_pred, dtype=float)
        if isinstance(y_test_pred, (float, int)):
            y_test_pred = np.full(y_test_np.shape, y_test_pred, dtype=float)

        y_train_pred = np.asarray(y_train_pred, dtype=float)
        y_test_pred = np.asarray(y_test_pred, dtype=float)

        # if prediction contains NaN, replace with 0.0 (or any other value) to avoid metric computation errors
        y_train_pred = np.nan_to_num(y_train_pred, nan=0.0, posinf=1e10, neginf=-1e10)
        y_test_pred = np.nan_to_num(y_test_pred, nan=0.0, posinf=1e10, neginf=-1e10)

        # Metrics
        train_r2  = r2_score(y_train_np, y_train_pred)
        train_mse = mean_squared_error(y_train_np, y_train_pred)
        train_mae = mean_absolute_error(y_train_np, y_train_pred)

        test_r2   = r2_score(y_test_np, y_test_pred)
        test_mse  = mean_squared_error(y_test_np, y_test_pred)
        test_mae  = mean_absolute_error(y_test_np, y_test_pred)

        result = {
            'algorithm': 'slim',
            'dataset': dataset,
            'seed_index': seed_idx,
            'seed': seed,
            'fset': fset_str,
            'train_size': train_size,
            'pop_size': pop_size,
            'num_gens': num_gens,
            'train_r2': train_r2,
            'train_mse': train_mse,
            'train_mae': train_mae,
            'test_r2': test_r2,
            'test_mse': test_mse,
            'test_mae': test_mae
        }

        print(f"✓ slim {dataset} seed{seed_idx} fset={fset_str} size={train_size} pop={pop_size} gen={num_gens}")
        return result

    except KeyboardInterrupt:
        raise
    except Exception as e:
        print(f"✗ slim {dataset} seed{seed_idx} fset={fset_str} size={train_size} pop={pop_size} gen={num_gens} error: {str(e)[:100]}")
        return None

CHECKPOINT_PATH = 'results_slim/slim_results.csv'

def load_checkpoint():
    """Return set of already-completed experiment keys."""
    if not os.path.exists(CHECKPOINT_PATH):
        return set()
    try:
        df = pd.read_csv(CHECKPOINT_PATH)
        completed = set()
        for _, row in df.iterrows():
            key = (int(row['seed_index']), row['dataset'], row['fset'],
                   int(row['train_size']), int(row['pop_size']), int(row['num_gens']))
            completed.add(key)
        return completed
    except Exception as e:
        print(f"Warning: could not read checkpoint ({e}), starting fresh")
        return set()

def save_result(result):
    """Append a single result row to the checkpoint CSV."""
    df_new = pd.DataFrame([result])
    if os.path.exists(CHECKPOINT_PATH):
        df_new.to_csv(CHECKPOINT_PATH, mode='a', header=False, index=False)
    else:
        df_new.to_csv(CHECKPOINT_PATH, index=False)

def main():
    os.makedirs('results_slim', exist_ok=True)

    # Resume from checkpoint
    completed_keys = load_checkpoint()
    print(f"Checkpoint: {len(completed_keys)} experiments already done")

    # Generate all parameter combinations and skip completed ones
    all_experiments = list(product(SEED_INDEXES, DATASET_NAMES, FSET_LIST, SIZE_LIST, POP_LIST, GENS_LIST))
    experiments = [e for e in all_experiments if e not in completed_keys]

    print(f"Running {len(experiments)}/{len(all_experiments)} remaining SLIM experiments...")

    if not experiments:
        print("Nothing to do — all experiments already completed.")
        return

    max_workers = max(1, cpu_count() - 1)
    print(f"Using {max_workers} workers for parallel execution")
    saved = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(run_single_experiment, e): e for e in experiments}
        for i, future in enumerate(as_completed(futures)):
            result = future.result()
            if result is not None:
                save_result(result)
                saved += 1
            if (i + 1) % 10 == 0:
                print(f"Progress: {i + 1}/{len(experiments)} remaining experiments completed ({saved} saved)")

    print(f"\n✓ Done. {saved} new results appended to {CHECKPOINT_PATH}")

if __name__ == '__main__':
    main()
