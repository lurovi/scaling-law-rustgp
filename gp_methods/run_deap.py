import pandas as pd
import numpy as np
from deap import base, creator, tools, algorithms, gp
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from concurrent.futures import ProcessPoolExecutor, as_completed
import operator
import math
import random
import os
from itertools import product
from multiprocessing import cpu_count
from functools import partial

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

def protected_div(a, b):
    try:
        return a / b if abs(b) > 0.001 else 1.0
    except:
        return 1.0

def protected_log(x):
    try:
        return math.log(abs(x)) if abs(x) > 0.001 else 0.0
    except:
        return 0.0

def protected_sqrt(x):
    try:
        return math.sqrt(abs(x))
    except:
        return 0.0

def protected_pow(a, b):
    try:
        if abs(a) < 0.001:
            return 0.0
        result = abs(a) ** abs(b)
        return result if abs(result) < 1e10 else 1.0
    except:
        return 1.0
    
def square(x):
    return x * x

def cube(x):
    return x * x * x

def random_uniform_constant():
    return random.uniform(-1, 1)

def get_ind_fitness_values(ind):
    return ind.fitness.values

def create_primitive_set(n_features, fset_str):
    pset = gp.PrimitiveSet("MAIN", n_features)
    
    funcs = fset_str.split(',')
    
    if 'sum' in funcs:
        pset.addPrimitive(operator.add, 2)
    if 'sub' in funcs:
        pset.addPrimitive(operator.sub, 2)
    if 'mul' in funcs:
        pset.addPrimitive(operator.mul, 2)
    if 'div' in funcs:
        pset.addPrimitive(protected_div, 2)
    if 'pow' in funcs:
        pset.addPrimitive(protected_pow, 2)
    if 'sin' in funcs:
        pset.addPrimitive(math.sin, 1)
    if 'cos' in funcs:
        pset.addPrimitive(math.cos, 1)
    if 'log' in funcs:
        pset.addPrimitive(protected_log, 1)
    if 'sqrt' in funcs:
        pset.addPrimitive(protected_sqrt, 1)
    if 'square' in funcs:
        pset.addPrimitive(square, 1)
    if 'cube' in funcs:
        pset.addPrimitive(cube, 1)
    if 'tanh' in funcs:
        pset.addPrimitive(math.tanh, 1)
    
    pset.addEphemeralConstant("rand", random_uniform_constant)
    return pset

def eval_fitness(individual, pset, X, y):
    func = gp.compile(expr=individual, pset=pset)
    try:
        y_pred = np.array([func(*x) for x in X])
        y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=1e10, neginf=-1e10)
        mse = mean_squared_error(y, y_pred)
        return (mse,)
    except:
        return (1e10,)

def run_single_experiment(params):
    seed_idx, dataset, fset_str, train_size, pop_size, num_gens = params
    
    try:
        import warnings
        warnings.filterwarnings('ignore')
        
        seed = load_random_seed(seed_idx)
        random.seed(seed)
        np.random.seed(seed)
        
        config = DATASET_CONFIG[dataset]
        
        # Load data
        train_path = f'../datasets/{dataset}_train_seed{seed_idx}.csv'
        
        df = pd.read_csv(train_path)
        # Take the first train_size rows for training and the last 'test_size' rows for testing from the same dataset .csv file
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
        
        # Setup DEAP
        pset = create_primitive_set(config['n_features'], fset_str)
        
        if hasattr(creator, "FitnessMin"):
            del creator.FitnessMin
        if hasattr(creator, "Individual"):
            del creator.Individual
            
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)
        
        toolbox = base.Toolbox()
        toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=4)
        toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("compile", gp.compile, pset=pset)
        toolbox.register("evaluate", eval_fitness, pset=pset, X=X_train, y=y_train)
        toolbox.register("select", tools.selTournament, tournsize=2)
        toolbox.register("mate", gp.cxOnePoint)
        toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
        toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
        
        toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=6))
        toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=6))
        
        # Evolution
        pop = toolbox.population(n=pop_size)
        hof = tools.HallOfFame(1)
        
        stats = tools.Statistics(get_ind_fitness_values)
        stats.register("min", np.min)
        
        algorithms.eaSimple(pop, toolbox, cxpb=0.8, mutpb=0.2, ngen=num_gens, 
                           stats=stats, halloffame=hof, verbose=False)
        
        # Evaluate best individual
        best_ind = hof[0]
        func = gp.compile(expr=best_ind, pset=pset)
        
        y_train_pred = np.array([func(*x) for x in X_train])
        y_train_pred = np.nan_to_num(y_train_pred, nan=0.0, posinf=1e10, neginf=-1e10)
        
        y_test_pred = np.array([func(*x) for x in X_test])
        y_test_pred = np.nan_to_num(y_test_pred, nan=0.0, posinf=1e10, neginf=-1e10)
        
        # Metrics
        train_r2 = r2_score(y_train, y_train_pred)
        train_mse = mean_squared_error(y_train, y_train_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        
        test_r2 = r2_score(y_test, y_test_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        result = {
            'algorithm': 'deap',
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
        
        print(f"✓ DEAP {dataset} seed{seed_idx} fset={fset_str} size={train_size} pop={pop_size} gen={num_gens}")
        return result
        
    except KeyboardInterrupt:
        raise
    except Exception as e:
        print(f"✗ DEAP {dataset} seed{seed_idx} fset={fset_str} size={train_size} pop={pop_size} gen={num_gens} error: {str(e)[:100]}")
        return None

CHECKPOINT_PATH = 'results_deap/deap_results.csv'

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
    os.makedirs('results_deap', exist_ok=True)

    # Resume from checkpoint
    completed_keys = load_checkpoint()
    print(f"Checkpoint: {len(completed_keys)} experiments already done")

    # Generate all parameter combinations and skip completed ones
    all_experiments = list(product(SEED_INDEXES, DATASET_NAMES, FSET_LIST, SIZE_LIST, POP_LIST, GENS_LIST))
    experiments = [e for e in all_experiments if e not in completed_keys]

    print(f"Running {len(experiments)}/{len(all_experiments)} remaining DEAP experiments...")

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
