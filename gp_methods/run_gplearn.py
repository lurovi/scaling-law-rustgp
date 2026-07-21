import pandas as pd
import numpy as np
from gplearn.genetic import SymbolicRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from itertools import product
from multiprocessing import cpu_count
from functools import partial

# Configuration
SEED_INDEXES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
DATASET_NAMES = ["1595_poker", "1191_BNG_pbc", "1196_BNG_pharynx"]
#FSET_LIST = ["sum,sub,mul,div", "sum,sub,mul,div,pow", "sum,sub,mul,div,sin,cos,log", "sum,sub,mul,div,square,cube,sqrt", "sum,sub,mul,div,tanh"]
FSET_LIST = ["sum,sub,mul,div"]
SIZE_LIST = [50, 100, 200, 500]
POP_LIST = [50, 100, 200, 500]
GENS_LIST = [50, 100, 200, 500]

DATASET_CONFIG = {
    "1595_poker": {"n_features": 25, "target_col": 25},
    "1191_BNG_pbc": {"n_features": 23, "target_col": 23},
    "1196_BNG_pharynx": {"n_features": 20, "target_col": 20}
}

def load_random_seed(seed_index):
    with open('../random_seeds.txt', 'r') as f:
        seeds = [int(line.strip()) for line in f]
    return seeds[seed_index - 1]

def map_function_set(fset_str):
    mapping = {
        'sum': 'add', 'sub': 'sub', 'mul': 'mul', 'div': 'div',
        'pow': 'max', 'sin': 'sin', 'cos': 'cos', 'log': 'log',
        'square': 'max', 'cube': 'max', 'sqrt': 'sqrt', 'tanh': 'max'
    }
    funcs = fset_str.split(',')
    gplearn_funcs = list(set([mapping.get(f, 'add') for f in funcs]))
    # gplearn requires at least add, sub, mul, div
    base_funcs = ['add', 'sub', 'mul', 'div']
    for f in base_funcs:
        if f not in gplearn_funcs:
            gplearn_funcs.append(f)
    return gplearn_funcs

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
        # Take the first train_size rows for training and the last 500000 rows for testing from the same dataset .csv file
        train_df = df.iloc[:train_size].copy()
        test_df = df.iloc[-500000:].copy()
        
        X_train = train_df.iloc[:, :config['n_features']].values
        y_train = train_df.iloc[:, config['target_col']].values
        X_test = test_df.iloc[:, :config['n_features']].values
        y_test = test_df.iloc[:, config['target_col']].values

        X_train = np.array(X_train, dtype=np.float64, order='F', copy=True)
        X_test = np.array(X_test, dtype=np.float64, order='F', copy=True)
        y_train = np.array(y_train, dtype=np.float64, order='F', copy=True)
        y_test = np.array(y_test, dtype=np.float64, order='F', copy=True)
        
        # Map function set
        function_set = map_function_set(fset_str)
        
        # Create and train model
        est = SymbolicRegressor(
            population_size=pop_size,
            generations=num_gens,
            tournament_size=2,
            stopping_criteria=0.0,
            const_range=(-1., 1.),
            init_depth=(1, 4),
            init_method='half and half',
            function_set=function_set,
            metric='mean absolute error',
            parsimony_coefficient=0.001,
            p_crossover=0.8,
            p_subtree_mutation=0.1,
            p_hoist_mutation=0.05,
            p_point_mutation=0.05,
            max_samples=1.0,
            verbose=0,
            n_jobs=1,
            random_state=seed
        )
        
        est.fit(X_train, y_train)
        
        # Predictions
        y_train_pred = est.predict(X_train)
        y_test_pred = est.predict(X_test)
        
        # Metrics
        train_r2 = r2_score(y_train, y_train_pred)
        train_mse = mean_squared_error(y_train, y_train_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        
        test_r2 = r2_score(y_test, y_test_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        result = {
            'algorithm': 'gplearn',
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
        
        print(f"✓ gplearn {dataset} seed{seed_idx} fset={fset_str} size={train_size} pop={pop_size} gen={num_gens}")
        return result
        
    except KeyboardInterrupt:
        raise
    except Exception as e:
        print(f"✗ gplearn {dataset} seed{seed_idx} fset={fset_str} size={train_size} pop={pop_size} gen={num_gens} error: {str(e)[:100]}")
        return None

CHECKPOINT_PATH = 'results_gplearn/gplearn_results.csv'

def load_checkpoint():
    """Return set of already-completed experiment keys and count."""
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
    """Append a single result row to the checkpoint CSV (thread-safe via append mode)."""
    df_new = pd.DataFrame([result])
    if os.path.exists(CHECKPOINT_PATH):
        df_new.to_csv(CHECKPOINT_PATH, mode='a', header=False, index=False)
    else:
        df_new.to_csv(CHECKPOINT_PATH, index=False)

def main():
    os.makedirs('results_gplearn', exist_ok=True)

    # Resume from checkpoint
    completed_keys = load_checkpoint()
    print(f"Checkpoint: {len(completed_keys)} experiments already done")

    # Generate all parameter combinations and skip completed ones
    all_experiments = list(product(SEED_INDEXES, DATASET_NAMES, FSET_LIST, SIZE_LIST, POP_LIST, GENS_LIST))
    experiments = [e for e in all_experiments if e not in completed_keys]

    print(f"Running {len(experiments)}/{len(all_experiments)} remaining gplearn experiments...")

    if not experiments:
        print("Nothing to do — all experiments already completed.")
        return

    max_workers = max(4, cpu_count() - 10) # max(1, cpu_count() - 1)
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
