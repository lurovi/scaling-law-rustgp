import math
import statistics
import sys
import json
import os
import random
import joblib
from pathlib import Path
from typing import Any, List, Tuple
import matplotlib.colorbar as colorbar
import matplotlib.colors as mcolors
from collections.abc import Callable
import seaborn as sns

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import spearmanr

from stat_test import is_mannwhitneyu_passed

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

            '''
plt.rcParams.update({
    "text.usetex": True, "font.family": "serif", "font.serif": "Computer Modern Roman",
    "text.latex.preamble": preamble,  'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False,
})


# =====================================p
# Helper functions
# =====================================

def spearman_footrule(origin: List[Any], estimated: List[Any], equality: Callable[[Any, Any], bool]) -> float:
    distance = 0
    for ie in range(len(origin)):
        exit_loop = False
        it = 0
        while not (exit_loop) and it < len(estimated):
            if equality(origin[ie], estimated[it]):
                distance += abs(ie - it)
                exit_loop = True
            it += 1
    n = len(origin)
    if n % 2 == 0:
        distance *= 3.0 / float(np.square(n))
    else:
        distance *= 3.0 / float(np.square(n) - 1.0)
    return distance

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
    # KEYS: dataset_name -> fset -> train_size -> pop -> gens -> metric -> list of values (one per seed)
    aggregated_results = {}
    metrics = ['train_rmse', 'test_rmse', 'test_mae', 'test_r2', 'diversity']
    ok = True
    for dataset_name in dataset_names:
        aggregated_results[dataset_name] = {}
        print(dataset_name)
        for fset in fset_list:
            print(f'  {fset}')
            aggregated_results[dataset_name][fset] = {}
            for train_size in train_size_list:
                aggregated_results[dataset_name][fset][train_size] = {}
                for pop in pop_list:
                    aggregated_results[dataset_name][fset][train_size][pop] = {}
                    for gens in gens_list:
                        aggregated_results[dataset_name][fset][train_size][pop][gens] = {metric: [] for metric in metrics}
                        for seed_index in seed_indexes:
                            result = load_single_results_file(dataset_name, fset, train_size, pop, gens, seed_index)
                            if result:
                                for metric in metrics:
                                    aggregated_results[dataset_name][fset][train_size][pop][gens][metric].append(result[metric])
                            else:
                                if not ignore_missing:
                                    ok = False
    if ok and persist:
        with open('aggregated_results.json', 'w') as f:
            json.dump(aggregated_results, f, indent=4)
    return aggregated_results if ok else {}


def build_dataset_from_aggregated_results(aggregated_results: dict, dataset_names: list[str], fset: str, seed_range_inclusive: tuple[int, int], compute_normalization_factor: bool, title: str) -> pd.DataFrame:
    if not compute_normalization_factor and len(dataset_names) != 1:
        raise ValueError("If compute_normalization_factor is False, dataset_names must contain exactly one dataset.")
    meta_dataset = {"TrainSize": [], "PopulationSize": [], "Generations": [], "NormalizedTestRMSE": []}
    for dataset_name in dataset_names:
        normalization_factor = 1.0
        inf_epsilon = 0.0
        max_value = 1e+100
        if compute_normalization_factor:
            #normalization_factor = statistics.median(aggregated_results[dataset_name][fset][str(50)][str(10)][str(10)]['test_rmse'][seed_range_inclusive[0]:seed_range_inclusive[1]+1])
            #if normalization_factor >= 1e+100:
            # Iterate over all values of the dict, fixing dataset name fset and seed range, discard values >= 1e+100, and among the rest take 10th percentile and 90th percentile.
            temp = []
            for train_size in aggregated_results[dataset_name][fset]:
                for pop in aggregated_results[dataset_name][fset][train_size]:
                    for gens in aggregated_results[dataset_name][fset][train_size][pop]:
                        values = [val for val in aggregated_results[dataset_name][fset][train_size][pop][gens]['test_rmse'][seed_range_inclusive[0]:seed_range_inclusive[1]+1] if val < 1e+100]
                        temp.extend(values)
            normalization_factor = max(temp)
            inf_epsilon = max(temp)
            max_value = max(temp)
        # Build the dataset by iterating over all combinations of train_size, pop, gens, fixing dataset name and fset, and for each combination, adding the corresponding features and target values for the specified seed range one by one.
        # If a value is >= 1e+100, replace it with (max_value + inf_epsilon) / normalization_factor. Otherwise, divide it by normalization_factor.
        for train_size in aggregated_results[dataset_name][fset]:
            for pop in aggregated_results[dataset_name][fset][train_size]:
                for gens in aggregated_results[dataset_name][fset][train_size][pop]:
                    for seed_index in range(seed_range_inclusive[0], seed_range_inclusive[1] + 1):
                        value = aggregated_results[dataset_name][fset][train_size][pop][gens]['test_rmse'][seed_index]
                        if value >= 1e+100:
                            target_value = (max_value + inf_epsilon) / normalization_factor
                        else:
                            target_value = value / normalization_factor
                        meta_dataset["TrainSize"].append(float(train_size))
                        meta_dataset["PopulationSize"].append(float(pop))
                        meta_dataset["Generations"].append(float(gens))
                        meta_dataset["NormalizedTestRMSE"].append(target_value)

    df = pd.DataFrame(meta_dataset)
    df.to_csv(f'meta_datasets/{title.replace(" ", "_")}_fset_{fset.replace(",", "_")}.csv', index=False)
    return df


def train_meta_dataset_regressor(
    df: pd.DataFrame, 
    title: str,
    random_state: int = 42,
    scaler_type: str = 'zscore',
    model_type: str = 'linear',
    aggregate_duplicates: bool = True,
    use_randomized_search: bool = True,
    n_iter: int = 50,
    cv_folds: int = 5
):
    """
    Train a meta-dataset regressor for ranking configurations.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with columns: TrainSize, PopulationSize, Generations, NormalizedTestRMSE
    title : str
        Title for saving the model
    random_state : int
        Random state for reproducibility
    scaler_type : str
        Type of scaler: 'zscore', 'minmax', 'robust'
    model_type : str
        Type of model: 'linear', 'elasticnet', 'decision_tree'
    use_randomized_search : bool
        Whether to use RandomizedSearchCV for hyperparameter tuning
    n_iter : int
        Number of iterations for RandomizedSearchCV
    cv_folds : int
        Number of cross-validation folds
    
    Returns:
    --------
    dict : Dictionary with model, predictions, ranking metrics, and spearman footrule distance
    """
    print("\n" + "="*60)
    print("\n" + "="*60)
    # Prepare data
    feature_columns = ['TrainSize', 'PopulationSize', 'Generations']
    target_column = 'NormalizedTestRMSE'

    if aggregate_duplicates:
        df = df.groupby(feature_columns, as_index=False)[target_column].median()

    X = df[feature_columns].to_numpy(dtype=np.float64)
    y = df[target_column].to_numpy(dtype=np.float64)
    
    # Select scaler
    scaler_dict = {
        'none': None,
        'zscore': StandardScaler(),
        'minmax': MinMaxScaler(),
        'robust': RobustScaler()
    }
    
    if scaler_type not in scaler_dict:
        raise ValueError(f"scaler_type must be one of {list(scaler_dict.keys())}")
    
    scaler = scaler_dict[scaler_type]
    
    # Select base model and hyperparameter grid
    if model_type == 'linear':
        base_model = LinearRegression()
        param_grid = {}  # No hyperparameters to tune for basic linear regression
        use_randomized_search = False  # No point in search for linear regression
        
    elif model_type == 'elasticnet':
        base_model = ElasticNet(random_state=random_state, max_iter=10000)
        param_grid = {
            'model__alpha': [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            'model__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
        }
        
    elif model_type == 'decision_tree':
        base_model = DecisionTreeRegressor(random_state=random_state)
        param_grid = {
            'model__max_depth': [3, 5, 7, 10, 15, 20, None],
            'model__min_samples_split': [2, 5, 10, 20, 50],
            'model__min_samples_leaf': [1, 2, 5, 10, 20],
            'model__max_features': [None, 'sqrt', 'log2']
        }
        
    else:
        raise ValueError("model_type must be one of ['linear', 'elasticnet', 'decision_tree']")
    
    # Create pipeline
    pipeline = Pipeline([
        ('scaler', scaler),
        ('model', base_model)
    ])
    
    # Train model with or without hyperparameter search
    if use_randomized_search and param_grid:
        print(f"Performing RandomizedSearchCV with {n_iter} iterations...")
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv_folds,
            scoring='neg_mean_squared_error',
            random_state=random_state,
            n_jobs=-1,
            verbose=1
        )
        search.fit(X, y)
        final_pipeline = search.best_estimator_
        print(f"Best parameters: {search.best_params_}")
        print(f"Best CV score (neg MSE): {search.best_score_:.6f}")
    else:
        print("Training model without hyperparameter search...")
        pipeline.fit(X, y)
        final_pipeline = pipeline
    
    # Predict on training set
    y_pred = final_pipeline.predict(X)
    
    # Create rankings
    # Lower RMSE is better, so we rank in ascending order
    ground_truth_indices = np.argsort(y)  # Indices that would sort y
    predicted_indices = np.argsort(y_pred)  # Indices that would sort y_pred
    
    # Create ranked lists (indices in ranked order)
    ground_truth_ranking = ground_truth_indices.tolist()
    predicted_ranking = predicted_indices.tolist()
    
    # Calculate Spearman's footrule distance
    spearman_footrule_dist = spearman_footrule(
        ground_truth_ranking,
        predicted_ranking,
        lambda x, y: x == y
    )

    # Also calculate Spearman's rank correlation coefficient for comparison
    spearman_corr, spearman_pval = spearmanr(y, y_pred)
    
    # Print results
    print("\n" + "="*60)
    print(f"Meta-Dataset Regressor Results: {title}")
    print("="*60)
    print(f"Model: {model_type}")
    print(f"Scaler: {scaler_type}")
    print(f"Training samples: {len(X)}")
    print("\nRanking Metrics (primary focus):")
    print(f"  Spearman's Footrule Distance: {spearman_footrule_dist:.6f}")
    print(f"  Spearman's Rank Correlation: {spearman_corr:.6f} (p-value: {spearman_pval:.6e})")
    
    # Save the pipeline
    os.makedirs('meta_models', exist_ok=True)
    model_filename = f"meta_models/{title.replace(' ', '_')}_{model_type}_{scaler_type}.joblib"
    joblib.dump(final_pipeline, model_filename)
    print(f"Model saved to: {model_filename}")
    print("="*60 + "\n")
    print("="*60 + "\n")
    
    return final_pipeline


# =====================================
# Plots
# =====================================

def heatmap(data, dataset, fset_list, size_list, pop_list, gens_list, start_seed_ind, end_seed_ind, combined=False):
    data = data[dataset]
    pop_list = sorted(pop_list, reverse=True)
    gens_list = sorted(gens_list, reverse=False)

    temp = []
    for metric in ['train_rmse', 'test_rmse']:
        for fset in fset_list:
            for size in size_list:
                for pop in pop_list:
                    for gens in gens_list:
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
                        values = [val if val < 1e+100 else max_value for val in data[fset][str(size)][str(pop)][str(gens)][metric][start_seed_ind:end_seed_ind + 1]]
                        # if not values:
                        #     plot_data[metric][fset][size][i][j] = float('nan')
                        #     continue
                        med = math.log10(statistics.median(values))
                        all_values.append(med)
                        plot_data[metric][fset][size][i][j] = med
                plot_data[metric][fset][size] = np.array(plot_data[metric][fset][size])
    
    vmin, vmax = min(all_values), max(all_values)
    
    if combined:
        plot = heatmap_callback(plot_data, 'combined', dataset, fset_list, size_list, pop_list, gens_list, vmin, vmax, combined=True)
        plot.savefig(f'img/heatmap_{dataset}_combined.png', dpi=300)
        #plot.savefig(f'img/heatmap_{dataset}_combined.pdf', dpi=800)
        plt.clf()
        plt.cla()
        plt.close()
    else:
        for metric in ['train_rmse', 'test_rmse']:
            plot = heatmap_callback(plot_data, metric, dataset, fset_list, size_list, pop_list, gens_list, vmin, vmax, combined=False)
            
            plot.savefig(f'img/heatmap_{dataset}_{metric}.png', dpi=300)
            #plot.savefig(f'img/heatmap_{dataset}_{metric}.pdf', dpi=800)
            plt.clf()
            plt.cla()
            plt.close()
    
    return vmin, vmax


def heatmap_callback(plot_data, metric, dataset, fset_list, size_list, pop_list, gens_list, vmin, vmax, combined=False):
    dataset_alias = {
        "1595_poker": r'\pokerDataset',
        "1191_BNG_pbc": r'\pbcDataset',
        "1196_BNG_pharynx": r'\pharynxDataset',
    }
    fset_alias = {
        "sum,sub,mul,div": r'\fsetId{1}',
        "sum,sub,mul,div,pow": r'\fsetId{2}',
        "sum,sub,mul,div,sin,cos,log": r'\fsetId{3}',
        "sum,sub,mul,div,square,cube,sqrt": r'\fsetId{4}',
        "sum,sub,mul,div,tanh": r'\fsetId{5}',
    }
    n, m = len(fset_list), len(size_list)
    fig = plt.figure(figsize=(12, 10), layout='constrained')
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
    
    cmap = plt.get_cmap('turbo')
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    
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
                            triangle_test = plt.Polygon(
                                [[col, row], [col + 1, row + 1], [col, row + 1]],
                                facecolor=test_color, edgecolor='gray', linewidth=0.25, linestyle='--'
                            )
                            ax[i][j].add_patch(triangle_test)
                        
                        # Upper-right triangle for train RMSE
                        train_val = train_data[row, col]
                        if not np.isnan(train_val):
                            train_color = cmap(norm(train_val))
                            triangle_train = plt.Polygon(
                                [[col, row], [col + 1, row], [col + 1, row + 1]],
                                facecolor=train_color, edgecolor='gray', linewidth=0.25, linestyle='--'
                            )
                            ax[i][j].add_patch(triangle_train)
                
                # Set limits and invert y-axis to match heatmap orientation
                ax[i][j].set_xlim(0, n_cols)
                ax[i][j].set_ylim(n_rows, 0)
                ax[i][j].set_aspect('equal')
            else:
                # Standard single-metric heatmap
                sns.heatmap(plot_data[metric][fset_list[i]][size_list[j]], ax=ax[i][j], vmin=vmin, vmax=vmax, cmap='turbo', cbar=False, 
                           linewidths=0.25, linecolor='gray', linestyle='--')
            
            ax[i][j].tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False)

            if i == n - 1:
                ax[i][j].set_xlabel('Generations', fontsize=14)
                ax[i][j].set_xticks(np.arange(len(gens_list)) + 0.5)
                ax[i][j].set_xticklabels(gens_list)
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
                ax[i][j].set_yticklabels(pop_list, rotation=0)
            else:
                # ax[i][j].grid(True, axis='both', which='major', color='gray', linestyle='--', linewidth=0.5)
                ax[i][j].tick_params(labelleft=False)
                ax[i][j].set_yticklabels([])
                if j == m - 1:
                    # axttt = ax[i][j].twinx()
                    ax[i][j].set_ylabel(fset_alias.get(fset_list[i], fset_list[i]), rotation=270, labelpad=14, fontsize=14)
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
        fig.suptitle(f"Heatmap of median {metric.replace('_', ' ').replace('rmse', 'RMSE')} for {dataset_alias.get(dataset, dataset)}", fontsize=20)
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
    handles = [plt.Line2D([0], [0], color=color, lw=4, label=label) for label, color in label_color_dict.items()]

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

    cmap = plt.get_cmap('turbo')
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
    palette = {'0': "#B60000", '1': "#06BC4F", '2': "#b10984", '3': "#5620bc"}
    palette_toroid = {r'\notoroid': "#B60000", r'\toroid{2}{1}': "#06BC4F", r'\toroid{2}{2}': "#b10984", r'\toroid{2}{3}': "#5620bc"}

    results_folder = '../results/'
    persist = True

    dataset_names = ["1595_poker", "1191_BNG_pbc", "1196_BNG_pharynx"]
    seed_indexes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
    fset_list = ["sum,sub,mul,div", "sum,sub,mul,div,pow", "sum,sub,mul,div,sin,cos,log", "sum,sub,mul,div,square,cube,sqrt", "sum,sub,mul,div,tanh"]
    size_list = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    pop_list = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    gens_list = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]

    aggregated_results = aggregate_results_files(dataset_names, fset_list, size_list, pop_list, gens_list, seed_indexes, persist=persist, ignore_missing=True)

    with open('aggregated_results.json', 'r') as f:
        data = json.load(f)
    quit()
    #for dataset in dataset_names:
    #    vmin, vmax = heatmap(data, dataset, fset_list, size_list=[50, 100, 500, 1000], pop_list=[10, 20, 50, 100, 200, 500, 1000], gens_list=[10, 20, 50, 100, 200, 500, 1000], start_seed_ind=0, end_seed_ind=19, combined=False)
    # make_colorbar(vmin=vmin, vmax=vmax)
    for dataset in dataset_names:
        df = build_dataset_from_aggregated_results(data, [dataset], "sum,sub,mul,div", (0, 19), compute_normalization_factor=True, title=f"meta_dataset_for_{dataset}")
        _ = train_meta_dataset_regressor(
            df,
            title=f"meta_dataset_for_{dataset}",
            random_state=42,
            scaler_type='none',
            model_type='linear',
            use_randomized_search=True,
            aggregate_duplicates=True,
            n_iter=50,
            cv_folds=5
        )

if __name__ == "__main__":
    main()
