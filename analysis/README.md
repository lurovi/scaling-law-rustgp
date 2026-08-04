# fANOVA + Shapley pipeline for the RustGP scaling-law meta-datasets

## What this does
Given one CSV per meta-dataset (schema: `SeedIndex,Dataset,Fset,TrainSize,PopulationSize,Generations,TrainRMSE,TestRMSE`),
this computes, per regression dataset (PHY/PBC/PKR) and per meta-dataset:

1. **Exact closed-form ANOVA decomposition** of log10(TestRMSE) into main effects
   (TrainSize, PopulationSize, Generations), all pairwise interactions, and the
   triple interaction — computed directly from the grid cell means (no surrogate
   model, no F-tests, exact for a complete factorial grid). This is the discrete
   analogue of Hutter et al.'s fANOVA, chosen because your design is a genuine
   full factorial grid rather than randomly sampled configurations.
2. **Exact Shapley apportionment** of that decomposition's variance among the
   3 hyperparameters (n=3, so no KernelSHAP/TreeSHAP approximation is needed —
   all 2³ coalitions are enumerated directly).
3. Optional **RandomForest surrogate + TreeSHAP dependence plots** (`--dependence-plots`)
   as a visual, non-exact companion showing the *direction/shape* of each effect.
4. **Cross-meta-dataset comparison**: independently re-runs 1–2 on the main
   (seen) grid, the validation grid (larger hyperparameter values), and any
   number of other-GP-implementation meta-datasets, then reports Spearman rank
   correlation of hyperparameter importance between every pair — this is how
   generalizability is assessed *without* asking any model to extrapolate.

## Requirements
```
pip install pandas numpy scikit-learn shap matplotlib
```
(no `statsmodels`/`fanova` package dependency — the ANOVA is computed in closed form)

## Usage
```bash
python3 fanova_shapley_pipeline.py --main meta_datasets/full_train_fset1.csv --validation meta_datasets/full_test_fset1.csv --other ../gp_methods/results_deap/deap_results.csv=deap    ../gp_methods/results_gplearn/gplearn_results.csv=gplearn ../gp_methods/results_operon/operon_results.csv=operon ../gp_methods/results_gomea/gomea_results.csv=gomea ../gp_methods/results_gsgp/gsgp_results.csv=gsgp ../gp_methods/results_slim/slim_results.csv=slim --outdir foutcome/ --dependence-plots --fset "sum,sub,mul,div" --max-not-large 1000 --reverse-main-validation --only-show-main --fanova-lib-validation

```

Key flags:
- `--fset`: which Fset to keep (defaults to F1, matching your decision to drop the function-set dimension after finding it had limited impact).
- `--max-not-large`: applied only to `--main` (mirrors your draft's "not large" filter, all 3 dims ≤ this value); `--validation` and `--other` are loaded without this cap.
- `--seed-min-main/--seed-max-main` and `--seed-min-validation/--seed-max-validation`: default to 1–20 and 21–30 respectively, matching your seed split.
- `--fanova-lib-validation`: applies fanova actual library directly and compares with the exact fanova to check for consistency.
- `--reverse-main-validation`: invert main and validation datasets
- `--only-show-main`: only show new main dataset between main and validation

## Outputs (all in `--outdir`)
- `grid_completeness_<label>.csv` — diagnostic: is each dataset's grid actually a complete factorial? (Required for the ANOVA step to be exact — it will error if not.)
- `anova_<label>.csv` — sum_sq / importance per term (main effects, pairwise, triple) per regression dataset.
- `shapley_<label>.csv` — exact Shapley importance per hyperparameter per regression dataset.
- `shapley_importance_comparison_matrix.csv` — pivoted comparison table across all meta-datasets.
- `shapley_ranking_spearman_correlations.csv` — the generalizability check: do importance rankings agree across main/validation/other-implementations?
- `shap_dependence_<label>_<dataset>_<feature>.png` — optional surrogate-based dependence plots (only with `--dependence-plots`).

## Important caveat
The exact ANOVA/Shapley decomposition requires each regression dataset's grid to
be a **complete factorial** (every combination of the sampled TrainSize/PopulationSize/
Generations levels present exactly once, after aggregating repetitions to a median).
Check `grid_completeness_*.csv` first — if any dataset is <100% complete, the
pipeline will raise an error for that dataset rather than silently producing a
biased decomposition (unbalanced designs bias the closed-form sum-of-squares split).

Also included: `make_synthetic_data.py`, which generates synthetic CSVs with your
exact schema (used to validate this pipeline) — useful as a template for checking
your real CSVs match the expected format before running.
