import pandas as pd
import numpy as np
import traceback
from pyoperon.sklearn import SymbolicRegressor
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
    """Map generic fset string to operon's allowed_symbols format."""
    mapping = {
        'sum':    'add',
        'sub':    'sub',
        'mul':    'mul',
        'div':    'div',
        'pow':    'pow',
        'sin':    'sin',
        'cos':    'cos',
        'log':    'logabs',   # protected: log(|x|)
        'sqrt':   'sqrtabs',  # protected: sqrt(|x|)
        'square': 'square',
        'cube':   'pow',      # no direct cube; use pow as fallback
        'tanh':   'tanh',
    }
    funcs = fset_str.split(',')
    operon_funcs = list(dict.fromkeys([mapping[f] for f in funcs if f in mapping]))
    # constant and variable are always required
    for required in ('constant', 'variable'):
        if required not in operon_funcs:
            operon_funcs.append(required)
    return ','.join(operon_funcs)

def run_single_experiment(params):
    seed_idx, dataset, fset_str, train_size, pop_size, num_gens = params

    try:
        import warnings
        warnings.filterwarnings('ignore')

        seed = load_random_seed(seed_idx)
        config = DATASET_CONFIG[dataset]

        # Load data
        train_path = f'../datasets/{dataset}_train_seed{seed_idx}.csv'

        df = pd.read_csv(train_path)
        # Take the first train_size rows for training and the last config['test_size'] rows for testing
        train_df = df.iloc[:train_size].copy()
        test_df = df.iloc[-config['test_size']:].copy()

        X_train = train_df.iloc[:, :config['n_features']].values
        y_train = train_df.iloc[:, config['target_col']].values
        X_test = test_df.iloc[:, :config['n_features']].values
        y_test = test_df.iloc[:, config['target_col']].values

        X_train = np.array(X_train, dtype=np.float64, order='F', copy=True)
        X_test = np.array(X_test, dtype=np.float64, order='F', copy=True)
        y_train = np.array(y_train, dtype=np.float64, order='F', copy=True)
        y_test = np.array(y_test, dtype=np.float64, order='F', copy=True)

        # Map function set
        allowed_symbols = map_function_set(fset_str)

        # Create and train model — all parameters set explicitly
        est = SymbolicRegressor(
            allowed_symbols=allowed_symbols,
            symbolic_mode=False,
            crossover_probability=0.8,
            crossover_internal_probability=0.9,
            mutation=None,                        # all mutation ops with equal weight
            mutation_probability=0.2,
            offspring_generator='basic',
            reinserter='keep-best',
            objectives=['mse'],
            optimizer='lm',
            optimizer_likelihood='gaussian',
            optimizer_batch_size=0,
            optimizer_iterations=0,               # disable coefficient optimization
            local_search_probability=1.0,
            lamarckian_probability=1.0,
            sgd_update_rule='constant',
            sgd_learning_rate=0.01,
            sgd_beta=0.9,
            sgd_beta2=0.999,
            sgd_epsilon=1e-6,
            sgd_debias=False,
            max_length=50,
            max_depth=6,                          # matches DEAP staticLimit height=6
            initialization_method='koza',         # koza = ramped half-and-half
            initialization_max_length=50,
            initialization_max_depth=4,           # matches init_depth=(1,4)
            female_selector='tournament',
            male_selector='tournament',
            population_size=pop_size,
            pool_size=None,                       # defaults to population_size
            generations=num_gens,
            max_evaluations=100_000_000,           # high enough to never cut short
            max_selection_pressure=100,
            comparison_factor=0,
            brood_size=10,
            tournament_size=2,                    # matches tournament_size=2
            irregularity_bias=0.0,
            epsilon=1e-5,
            model_selection_criterion='minimum_description_length',
            add_model_scale_term=True,
            add_model_intercept_term=True,
            uncertainty=None,
            n_threads=1,                          # process-level parallelism
            max_time=None,
            random_state=seed,
            warm_start=False,
        )

        est.fit(X_train, y_train)

        # Predictions
        y_train_pred = est.predict(X_train)
        y_test_pred = est.predict(X_test)

        # make a hard copy of y_train_pred and y_test_pred to ensure they are not views of the original arrays and to ensure that they can be accessed in both read and write mode without issues. This is important for the metrics calculations that follow.
        y_train_pred = np.array(y_train_pred, dtype=np.float64, order='F', copy=True)
        y_test_pred = np.array(y_test_pred, dtype=np.float64, order='F', copy=True)

        # replace NaN and inf values with large finite numbers to avoid issues in metrics
        y_train_pred = np.nan_to_num(y_train_pred, nan=1e10, posinf=1e10, neginf=-1e10)
        y_test_pred = np.nan_to_num(y_test_pred, nan=1e10, posinf=1e10, neginf=-1e10)

        # Metrics
        train_r2 = r2_score(y_train, y_train_pred)
        train_mse = mean_squared_error(y_train, y_train_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)

        test_r2 = r2_score(y_test, y_test_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)

        result = {
            'algorithm': 'operon',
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

        print(f"✓ operon {dataset} seed{seed_idx} fset={fset_str} size={train_size} pop={pop_size} gen={num_gens}")
        return result

    except KeyboardInterrupt:
        raise
    except Exception as e:
        print(f"✗ operon {dataset} seed{seed_idx} fset={fset_str} size={train_size} pop={pop_size} gen={num_gens} error: {str(e)[:100]}")
        traceback.print_exc()
        return None

CHECKPOINT_PATH = 'results_operon/operon_results.csv'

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
    os.makedirs('results_operon', exist_ok=True)

    # Resume from checkpoint
    completed_keys = load_checkpoint()
    print(f"Checkpoint: {len(completed_keys)} experiments already done")

    # Generate all parameter combinations and skip completed ones
    all_experiments = list(product(SEED_INDEXES, DATASET_NAMES, FSET_LIST, SIZE_LIST, POP_LIST, GENS_LIST))
    experiments = [e for e in all_experiments if e not in completed_keys]

    print(f"Running {len(experiments)}/{len(all_experiments)} remaining operon experiments...")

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

