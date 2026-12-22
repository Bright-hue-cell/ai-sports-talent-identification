# AI-Enabled Sports Talent Identification: Reproducible Experiments

This repository contains Python scripts and outputs for a **synthetic-data methodological stress test** of data completeness in AI-enabled sports talent identification.

The experiments investigate four distinct dimensions:

1. **Predictive accuracy** — mean absolute error (MAE) against a constructed synthetic target.
2. **Ranking stability** — Spearman rank correlation and top-20% overlap/turnover between complete-data and missing-data predictions.
3. **Selection-rate disparity** — changes in the proportion of profiles above a common complete-data selection threshold.
4. **Input/data-integrity sensitivity** — prediction changes and top-20% selection flips after controlled perturbations to synthetic input records.

## Important scope and limitations

All profiles and targets are synthetic. The group labels are randomly assigned simulation labels; the groups differ only in the imposed feature-missingness rates. They do not represent real demographic, geographic, socioeconomic, or institutional populations. The target is a weighted combination of five generated performance-like features plus noise, not observed future sporting success. The perturbation test measures model sensitivity to altered inputs; it does not demonstrate a real cyberattack or compromise of a deployed system.

The 30 repetitions are Monte Carlo runs. Confidence intervals and paired tests describe variability across simulation seeds conditional on the stated data generator and model configuration; they are not population-level estimates about real athletes.

## Ranking-stability experiment

The targeted ranking-stability experiment uses:

- 30 simulation seeds: `20261222` through `20261251`;
- 3,000 synthetic training profiles and 1,200 test profiles per seed;
- five features: sprint, endurance, agility, technical ability, and consistency;
- a Random Forest regressor with 80 trees and `min_samples_leaf=4`;
- median imputation fitted on the complete training data;
- test-time feature missingness of 10% per feature in the higher-data-access-labelled group and 45% in the lower-data-access-labelled group;
- a within-group top-20% comparison for subgroup ranking metrics.

### Run it

Use Python 3.10 or later. From this directory, install dependencies and run:

```bash
python -m pip install -r requirements.txt
python ranking_stability_experiment.py
```

The script writes these files into the same directory:

- `ranking_stability_by_seed.csv` — seed-level metrics for all test profiles and each labelled subgroup;
- `ranking_stability_summary.csv` — mean and standard deviation by scope;
- `ranking_stability_statistics.json` — paired subgroup contrasts, confidence intervals, test statistics, and configuration.

## Interpreting the ranking metrics

- **Spearman correlation** compares the ordering of predictions from complete and missing test data.
- **Top-20% overlap** is the intersection of the two top-20% sets divided by the top-set size.
- **Top-20% membership flip rate** is `1 - top-20% overlap`; it represents the proportion of top-set slots displaced.
- Subgroup top-20% metrics are calculated within each subgroup separately. They should not be confused with the global-threshold selection-rate analysis in the primary robustness experiment.

## Existing robustness outputs

The broader experiment package also includes model comparison, missingness sweep, imputation comparison, primary group-level results, perturbation results, and statistical summaries. The corresponding scripts and CSV/JSON outputs should be retained alongside this targeted ranking-stability experiment.

## Reproducibility note

The ranking-stability script uses fixed seeds and an explicit model configuration. Results may vary slightly across software/library versions or numerical implementations. Record the Python and dependency versions used for any formal replication.
