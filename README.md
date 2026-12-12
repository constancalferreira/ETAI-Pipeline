# Constança Ferreira - 20260504

## Overview
This repository hosts the progressive development of an end-to-end predictive pipeline structured for the Exploratory Topics in Artificial Intelligence (ETAI) course. The primary objective is to predict two-year criminal recidivism (two_year_recid) using historical and demographic data of defendants from the COMPAS dataset, which is the real dataset investigated by ProPublica in 2016 to audit risk-assessment algorithms used in US courts.

## Dataset Variables

The table below outlines each variable in the COMPAS dataset, its role in the pipeline, its meaning, and how it is handled during data cleaning and preprocessing.

| Variable Name | Role in Pipeline | Description | Preprocessing Insights |
| :--- | :--- | :--- | :--- |
| **`two_year_recid`** | Target ($y$) | Binary indicator of whether the individual reoffended within two years ($1 = \text{Yes}, 0 = \text{No}$). | Used as the primary target label for all classification models and metric calculations. |
| **`id`** | Dropped (`drop_columns`) | Unique row/individual identifier. | Excluded from features (`drop_columns`) to prevent models from memorizing row IDs. |
| **`decile_score`** | Dropped (`drop_columns`) | COMPAS proprietary risk score decile (1 to 10). | Excluded from features (`drop_columns`) because it is COMPAS's own proprietary score; retained only for external fairness audits (false positive rate comparisons). |
| **`score_text`** | Dropped (`drop_columns`) | Risk category text ("Low", "Medium", "High"). | Excluded from features (`drop_columns`) and utilized strictly as a baseline benchmark in the fairness report to evaluate COMPAS's own predictions. |
| **`race`** | Sensitive Attribute | Demographic racial category of the individual (e.g., African-American, Caucasian, Hispanic, Asian, Native American, Other). | **Never used as a feature** (`sensitive_attr`). Designated exclusively for calculating group-level False Positive Rates in the fairness audit. |
| **`sex`** | Categorical Feature | Biological sex of the individual (Male, Female). | Canonicalized to standard capitalised spellings ("Male", "Female")|
| **`age_cat`** | Categorical Feature | Age bracket grouping (e.g., Less than 25, 25-45, Greater than 45). | Treated as a categorical feature, mapped, and encoded within the column transformer pipeline. |
| **`c_charge_degree`** | Categorical Feature | Degree of the current criminal charge (F = Felony, M = Misdemeanor). | Canonicalized via diagnostic rules, treated as a source for missingness flags (`c_charge_degree_was_missing`), and encoded. |
| **`age`** | Numeric Feature | Age of the individual in years. | Bounded by domain validity rules ($18 \le \text{age} \le 100$); handled via median imputation and robust scaling. |
| **`priors_count`** | Numeric Feature | Number of prior offenses recorded for the individual. | Cleaned from text tokens, bounded ($0 \le \text{priors\_count} \le 60$), triggered missingness indicator flags (`priors_count_was_missing`), and scaled. |
| **`juv_fel_count`** | Numeric Feature | Count of juvenile felony charges. | Validated against domain rules ($\ge 0$); imputed and scaled as a numeric feature. |
| **`juv_misd_count`** | Numeric Feature | Count of juvenile misdemeanor charges. | Imputed and scaled as part of the standard numeric feature set. |
| **`juv_other_count`** | Numeric Feature | Count of other miscellaneous juvenile charges. | Imputed and scaled as part of the numeric feature set. |
| **`prior_offenses`** | Redundant (`drop_columns`) | Legacy duplicate/redundant column tracking prior offenses. | Dropped automatically during `clean_dataset()` based on `diagnostic_config["redundant_columns"]`. |
| **`age_in_months`** | Redundant (`drop_columns`) | Age expressed in months. | Dropped automatically as a redundant column during dataset cleaning. |
| **`juvenile_total`** | Redundant (`drop_columns`) | Aggregated total of juvenile offenses. | Dropped automatically as a redundant column to prevent multicollinearity with individual juvenile counts. |

## Project structure

```
.
├── main.py                # entry point: run the whole pipeline
├── config.yaml             # all tunable settings live here
├── requirements.txt
├── src/
│   ├── data.py             # loading
│   ├── preprocessing.py    # cleaning + train/test split
│   ├── model.py             # model construction
│   ├── evaluate.py         # accuracy metrics + fairness check
│   └── results.py          # saves each run's report to disk
├── results/                # created automatically -- one file per run (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md            # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| **3** | EDA Diagnostics & Preprocessing | Transition to **Evidence-Based Diagnostics**: statistical missingness tests (Chi-square and Cramér's V), domain rule validation, rigorous duplicate detection, and multicollinearity analysis. Implementation of a robust cleaning recipe, smart imputation with binary indicators for MNAR columns (`_was_missing`), and integration of a data-leakage-proof `ColumnTransformer`. |
| **4** | Preprocessing & Cross-Validation | Setting aside a locked 20% test set so we can evaluate models honestly via stratified 5-fold cross-validation instead of trusting a single split. Switched to scikit-learn's cross-fitting target encoder to prevent data leakage, cleaned up categorical placeholder bugs (like `"nan"` strings), decoupled de-duplication so new inference data works smoothly, and added dummy and random forest benchmarks. |
| **5** | Ensembles & Hyperparameter Tuning | Implementation and hyperparameter tuning of ensemble architectures (Decision Trees, Random Forest, Oblique Random Forest and AdaBoost) via nested cross-validation (5 outer folds, 30 Optuna inner trials). Implemented and evaluated custom feature engineering and non-tree base estimator boosting. |
| **7** | Evaluation Metrics & Scoreboard | Probability tracking, multi-metric evaluation, threshold-free ranking via ROC-AUC, class weighting analysis, corrected paired t-tests, and automated scoreboard logging. |
| **8** | XGBoost & Feature Selection | Integrated XGBoost with its internal split brakes (gamma, reg_alpha, etc.), built a leakage-proof VoteSelector pipeline step with temporary caching for fast tuning, and evaluated feature reduction against noise. |
| **9** | Generalizing Beyond COMPAS (Adult Income) | Refactored data loading and fairness audits to be completely dataset-agnostic, stripping out hardcoded variables. Introduced separate YAML configs (config_adult.yaml) to test modularity, and compared models results. |
| **10** | Missing Values & Deployment | Advanced model-based imputation strategies (KNNImputer, IterativeImputer / MICE, and missForest), feature-first scaling order, automated pipeline serialization via joblib (models/model.joblib), and a new terminal prediction script (predict.py) for evaluating unseen data. |
| **11** | Outliers & Anomaly Scoring | Added `AnomalyScore` transformer, integrated it into `build_pipeline()` after preprocessing, configured it via `anomaly` in `config.yaml`, and logged the anomaly method in runs and scoreboards. |
| **13** | Model Explanations | Added validation-fold permutation importance, global and local SHAP, and local LIME explanations. `main.py` saves explanation plots and report text under `results/explain_<run>/`. |

---

## Feature Engineering
Three engineered features were implemented:
* **`total_contacts`**: Total lifetime interactions (`priors_count + juv_fel_count + juv_misd_count + juv_other_count`).
* **`felony_concentration`**: Proportion of juvenile felonies relative to total contacts.
* **`priors_per_adult_year`**: Adult criminal velocity (`priors_count / (age - 17)`).

All three features rely entirely on deterministic arithmetic and fixed thresholds with zero parameters learned from training labels, making them completely free of data leakage and safe to compute before splitting.

## Selection Metric
**ROC-AUC** was chosen as the primary selection metric because COMPAS functions fundamentally as a risk-scoring and ranking tool rather than an immediate hard decision-maker. By evaluating the model's ordering quality across every possible threshold simultaneously, ROC-AUC avoids locking the pipeline into a subjective 0.5 classification cutoff prematurely, leaving threshold optimization as a separate downstream decision.

## Feature Selection
To test whether removing redundant or noisy columns helps or hurts performance, we evaluated our tuned XGBoost pipeline both with and without the `VoteSelector` step.

* **XGBoost without Feature Selection (All 13 features):** Mean ROC-AUC = **0.728 ± 0.013**
* **XGBoost with Feature Selection (`min_votes: 1`):** Mean ROC-AUC = **0.726 ± 0.011**
* **Features Kept (4 of 13):** `numeric__age`, `numeric__priors_count`, `numeric__total_contacts`, and `numeric__priors_per_adult_year`.

The smaller model (retaining only 4 key features) performs nearly identically to the full model, yielding a negligible ROC-AUC difference of just -0.002 that is well within the fold standard deviation. This shows that tree-based gradient boosting is robust to minor feature redundancy, as the core signal is heavily concentrated in age and criminal history metrics. While I would likely keep feature selection disabled or lightly tuned for final deployment to keep the pipeline simple and avoid over-filtering, the voting selector proves it can aggressively strip away uninformative variables without sacrificing predictive power.

## COMPAS Scoreboard

| Model | Tuned | Feature Selection | ROC-AUC | Std | Untuned | Floor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| xgboost | True | off | **0.728** | 0.013 | 0.722 | 0.500 |
| gradient_boosting | True | NaN | **0.727** | 0.014 | 0.726 | 0.500 |
| oblique_random_forest | True | NaN | **0.726** | 0.013 | 0.680 | 0.500 |
| adaboost | True | NaN | **0.726** | 0.014 | 0.722 | 0.500 |
| xgboost | True | min_votes 1 | **0.726** | 0.011 | 0.720 | 0.500 |
| random_forest | True | NaN | **0.726** | 0.013 | 0.684 | 0.500 |
| hist_gradient_boosting | True | NaN | **0.726** | 0.014 | 0.713 | 0.500 |
| logistic_regression | False | NaN | **0.723** | 0.013 | 0.723 | 0.500 |
| xgboost | False | NaN | **0.722** | 0.015 | 0.722 | 0.500 |
| xgboost | False | min_votes 2 | **0.720** | 0.014 | 0.720 | 0.500 |
| decision_tree | True | NaN | **0.717** | 0.011 | 0.587 | 0.500 |
| naive_bayes | True | NaN | **0.714** | 0.010 | 0.701 | 0.500 |
| hist_gradient_boosting | False | NaN | **0.713** | 0.016 | 0.713 | 0.500 |
| dummy | False | NaN | **0.500** | 0.000 | 0.500 | 0.500 |
---

## Conclusion
Gradient Boosting achieves the highest honest validation accuracy at 0.727, closely followed by a four-way tie between Random Forest, Oblique Random Forest, AdaBoost, and Hist. Gradient Boosting at 0.726. Because Gradient Boosting's lead of +0.001 over these models is much smaller than the fold-to-fold standard deviation (0.014), the difference is statistically negligible; for all practical purposes, all top-performing ensemble architectures tie.

The optimized hyperparameters align well with model theory: tree-based ensembles converged on robust regularization to prevent overfitting on noisy tabular data, relying on shallow depths and smart subsampling constraints. 

Ultimately, I would report Gradient Boosting's honest nested cross-validation accuracy of **0.727 (± 0.014)** as my final result because nested cross-validation provides an honest evaluation that prevents data leakage and tuning optimism, giving me a reliable estimate of how my pipeline will generalize.

## Beyond COMPAS 

To test pipeline modularity and robustness, migration from the COMPAS recidivism domain to the Adult Income census dataset was performed. Execution of the pipeline is handled directly via python main.py config_adult.yaml. Dataset migration exposed several hardcoded assumptions tied specifically to crime records, such as missing feature engineering columns like priors_count, which was resolved by adding safety checks to skip domain-specific features if absent. Additionally, sex was chosen as the sensitive attribute over other demographic options to audit well-documented socio-economic and gender-based wage gaps in income prediction. To implement this, sex was excluded from predictive features to keep the model blind while retaining it in metadata for fairness audits, and COMPAS-specific risk scores were made optional in evaluation scripts.

### Results Table 
| Model | Tuned | Feature Selection | ROC-AUC | Std | Untuned | Floor |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **xgboost** | **False** | **min_votes 2** | **0.911** | **0.014** | **0.911** | **0.500** |
| gradient_boosting | False | min_votes 2 | 0.911 | 0.015 | 0.911 | 0.500 |
| xgboost | True | min_votes 1 | 0.909 | 0.014 | 0.911 | 0.500 |
| gradient_boosting | False | off | 0.908 | 0.015 | 0.908 | 0.500 |
| hist_gradient_boosting | False | min_votes 2 | 0.906 | 0.015 | 0.906 | 0.500 |
| xgboost | False | off | 0.906 | 0.017 | 0.906 | 0.500 |
| random_forest | True | min_votes 1 | 0.905 | 0.014 | 0.894 | 0.500 |
| xgboost | False | off | 0.905 | 0.016 | 0.905 | 0.500 |
| adaboost | False | min_votes 2 | 0.903 | 0.016 | 0.903 | 0.500 |
| random_forest | False | off | 0.899 | 0.017 | 0.899 | 0.500 |
| hist_gradient_boosting | False | off | 0.898 | 0.015 | 0.898 | 0.500 |
| adaboost | False | off | 0.898 | 0.014 | 0.898 | 0.500 |
| logistic_regression | False | min_votes 2 | 0.896 | 0.014 | 0.896 | 0.500 |
| logistic_regression | False | off | 0.895 | 0.013 | 0.895 | 0.500 |
| oblique_random_forest | False | min_votes 2 | 0.892 | 0.018 | 0.892 | 0.500 |
| random_forest | False | min_votes 2 | 0.891 | 0.018 | 0.891 | 0.500 |
| decision_tree | True | min_votes 2 | 0.881 | 0.019 | 0.730 | 0.500 |
| naive_bayes | False | min_votes 2 | 0.875 | 0.014 | 0.875 | 0.500 |
| naive_bayes | False | off | 0.865 | 0.008 | 0.865 | 0.500 |
| oblique_random_forest | False | off | 0.859 | 0.009 | 0.859 | 0.500 |
| decision_tree | False | min_votes 2 | 0.731 | 0.023 | 0.731 | 0.500 |
| decision_tree | False | off | 0.721 | 0.028 | 0.721 | 0.500 |

### Conclusion
Gradient boosting and XGBoost outperformed all other models, easily beating the baseline (ROC-AUC = 0.500). The highest performance came from XGBoost with feature selection, reaching a validation ROC-AUC of 0.911 (0.014). Full hyperparameter tuning yielded a nearly identical 0.909, confirming that default parameters with noise reduction were already optimal. Using VoteSelector successfully dropped noise from the 25 anonymized columns (v01–v25), keeping only 8 key features: age, education_num, capital_gain, capital_loss, hours_per_week, marital_status, occupation, and relationship.

## Missing Values

To ensure the pipeline remains robust when processing unseen records, missing values are addressed before modeling without introducing data leakage. Categorical gaps are populated with the most frequent category. For numeric attributes, `preprocessing.imputation.numeric_strategy` allows for flexible imputation configurations:

| Strategy | Imputation Mechanism | Operational Details |
| :--- | :--- | :--- |
| `median` / `mean` | Replaces missing values using training partition medians or means | High-performance baseline approach |
| `knn` | Imputes values using the average of the $k$-nearest neighbor instances | Requires prior scaling (handled upstream within the pipeline) |
| `iterative` | Estimates values via iterative multivariate linear regression across features (MICE) | Produces a single completed dataset over multiple iterations |
| `random_forest` | Predicts missing values using dedicated random forest regressors per feature (missForest) | Captures complex non-linear feature interactions at a higher computational cost |

All imputers are strictly fitted within cross-validation folds using feature columns only, avoiding target leakage and ensuring identical behavior during production inference. Binary indicator flags (`_was_missing`) are automatically appended via `mnar_indicator_sources` to preserve informative missingness patterns.

### Anomaly Scoring

Before running the detectors, I expected that high anomaly scores might capture unusual offense histories and slightly help prediction, while outliers would reoffend at a higher rate. Across default logistic_regression runs, ROC-AUC was essentially unchanged across `none` (**0.723 ± 0.013**), `isolation_forest` (**0.723 ± 0.013**), and `lof` (**0.722 ± 0.012**). Looking at the top 5% most anomalous development rows (`n = 289` vs. `n = 5,482` for the rest), reoffending rates were **75.4% vs. 43.5%** for Isolation Forest and **56.4% vs. 44.5%** for LOF. While Isolation Forest's top 5% has a substantially higher reoffending rate than the rest, appending `anomaly_score` did not improve significantly CV ROC-AUC. Logistic regression already captures the underlying feature patterns driving risk, whereas LOF primarily reflects local neighborhood density differences rather than a strong shift in recidivism.

## Model Explanations

The final logistic-regression pipeline was explained using five-fold validation permutation importance, SHAP, and LIME. This run used 5,771 development rows, a 1,000-row SHAP sample, and the configured local examples (COMPAS IDs 2656 and 9783). The plots below were generated by `python main.py`; all outputs are saved in the timestamped `results/explain_<run>/` folder.

### Global feature importance

The top three features are the same in both rankings and in the same order:

| Rank | Permutation importance (ROC-AUC drop) | Drop (mean ± fold std) | SHAP mean absolute contribution | Mean |
|---:|---|---:|---|---:|
| 1 | `priors_per_adult_year` | 0.0902 ± 0.0092 | `priors_per_adult_year` | 0.0921 |
| 2 | `age` | 0.0305 ± 0.0028 | `age` | 0.0470 |
| 3 | `priors_count` | 0.0253 ± 0.0030 | `priors_count` | 0.0263 |

The agreement suggests that the features that move probabilities most are also the features that help the model rank outcomes correctly. The gap between the first and second feature is large: adult criminal-history velocity (`priors_count / (age - 17)`) dominates this fitted model. The two methods measure different things: permutation importance is the validation ROC-AUC loss after shuffling a raw input column, while SHAP is the average absolute probability contribution on the final model's inputs.

![Global permutation and SHAP rankings](docs/explanations/rankings.png)

### Two individual explanations

**ID 9783: high predicted probability (0.880).** SHAP starts at the background average of 0.510. The strongest contribution is `priors_per_adult_year` (+0.274); age (+0.044) and prior offenses (+0.026) also push upward. LIME tells a similar local story: high adult criminal-history velocity adds +0.289, more than four priors adds +0.095, and age at or below 25 adds +0.094. Its fidelity is **0.71**, so this is a useful local approximation, though it is still an approximation rather than the model itself.

![SHAP and LIME explanation for ID 9783](docs/explanations/person_9783.png)

**ID 2656: low predicted probability (0.246).** SHAP again starts at 0.510. Age (-0.121) and low adult criminal-history velocity (-0.093) are the main downward contributions, with age category and priors contributing less. LIME agrees on the two strongest downward signals (age over 42: -0.127; low adult criminal-history velocity: -0.100), but its fidelity is only **0.22**. Treat this LIME explanation as a rough sketch, not a trustworthy account of the local model behavior.

![SHAP and LIME explanation for ID 2656](docs/explanations/person_2656.png)

These are explanations of this fitted model's predictions, not causal effects or evidence about individual risk. SHAP contributions depend on the background sample; LIME's local fit can be unstable and should be interpreted alongside its fidelity score.

## Predicting New Data 

At the conclusion of a training run, `main.py` serializes the complete fitted scikit-learn `Pipeline`, including learned scalers, target encoders, feature selectors, and trained estimators to `models/model.joblib` as specified by `output.model_path` in `config.yaml`.

Unseen datasets can be evaluated directly from the command line without requiring target labels:
```bash
python predict.py data/compas_new_people.csv predictions.csv
```

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, loads and preprocesses the data, trains the model, and prints:
- **train accuracy and test accuracy, side by side.** Comparing the two is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises. 
- a classification report on the test set
- a false-positive-rate-by-race comparison between our model and
  COMPAS's own score

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Dataset

See `data/README.md`.
