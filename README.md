# Bacteremia Prediction using Ensemble Machine Learning

## Overview
Academic team project — Medical Data Science Challenge 1, University of Strasbourg, October 2026 (Group 3).

The objective is to predict the presence of bacteremia in patients with suspected bloodstream infection using clinical and laboratory variables. The target is blood culture positivity, not mortality.

## Dataset
- 11,753 training observations, 51 candidate predictors.
- 944 positive observations (8.03%); 10,809 negative observations.
- 2,938 unlabeled test observations.
- Source: modified dataset from the General Hospital of Vienna, Austria (2006–2010), approved for public use according to the challenge brief (DC 2019-0054).
- Target: `BloodCulture` (no = 0, yes = 1). ID is excluded from model features.

Raw data are not redistributed here. See [data documentation](data/README.md).

## Methodology
1. Clinical feature engineering: missing measurement count, neutrophil-to-lymphocyte ratio (NLR), platelet-to-lymphocyte ratio (PLR), CRP/albumin, leukocyte–CRP interaction, BUN/creatinine and platelet/leukocyte ratio.
2. Model-specific preprocessing: missing-value indicators, categorical imputation and one-hot encoding, native NaN handling for tree models, median imputation and quantile transformation for logistic regression.
3. Stratified five-fold cross-validation with preprocessing inside each model pipeline.
4. Super Learner-style ensemble: two histogram gradient boosting classifiers, a random forest (500 trees), and logistic regression. Nonnegative weights summing to one are selected by maximizing average precision on out-of-fold predictions.
5. Decision threshold selected by maximizing a smoothed F1 curve on out-of-fold probabilities.
6. Refit on all training observations and generate binary test predictions.

## Final notebook results
| Metric | Value |
|---|---:|
| F1-score | 0.3583 |
| Precision | 0.3121 |
| Recall | 0.4206 |
| ROC-AUC | 0.7895 |
| Average precision (reported as AUC-PR) | 0.2952 |
| Brier score | 0.0650 |
| Decision threshold | 0.175 |

Ensemble weights: HGB1 0.10, HGB2 0.20, Random Forest 0.30, Logistic Regression 0.40.

The submitted prediction file contains 309 positive and 2,629 negative predictions (2,938 total). These are predicted labels, not confirmed diagnoses.

## Deep learning comparison
The team presentation also describes a PyTorch MLP (128–64–32 hidden units, BatchNorm, SiLU, dropout). Its reported F1 was 0.3241 versus 0.3601 for the presentation's ensemble version. The final notebook reports slightly different ensemble values; the table above uses the final notebook. The MLP training code was not included in the supplied final notebook.

## Limitations
- Ensemble weights and threshold were tuned and assessed on the same OOF predictions; a nested or independent validation set is needed for an unbiased estimate of final model performance.
- Test labels and official challenge ranking were not supplied.
- Missing measurements may reflect local ordering practices, which can limit transportability.
- This is an academic research prototype, not a clinically validated diagnostic tool.

## Reproducibility
Use Python 3 and install dependencies with `pip install -r requirements.txt`.
The original notebook expects `bacteriemie.csv.gz` and optionally `bacteriemie_test.csv.gz` in its working directory. Run in an environment with these authorized files. The [final notebook](notebooks/bacteremia_prediction_super_learner.ipynb) and its [Python script export](scripts/bacteremia_prediction.py) are available in this private repository. From the repository root, place authorized input files in the working directory and run `python scripts/bacteremia_prediction.py` to train and optionally predict. For inference with a saved model, run `python scripts/bacteremia_prediction.py bacteriemie_test.csv.gz`. Public sharing of group deliverables requires checking team permissions. The original slides are not included yet.

See [aggregate results](results/README.md) and [learning resources](references/README.md).

## Credits
Group 3 — Redouane Kenniche, Abelard Mugisha, Yohaldère Durimel, Mohamed Mhaimid, Matéo Boschi, Fatima Moumen (as listed in the group presentation).

Academic project, Master Intelligence en données de santé, University of Strasbourg.
Portfolio: https://github.com/DurimelY
