# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository is my capstone project: an internal Subscriber Retention & Support Copilot built on synthetic Tata Play data (all values are fictional, money is in INR).

It has four connected parts:

- **Part A – Data Foundation:** audit and clean the raw subscriber and recharge exports, store them in SQLite and query them with SQL.
- **Part B – Churn Prediction:** predict which subscribers will cancel in April 2026.
- **Part C – Segments, Spend Model and Revenue at Risk:** group subscribers with K-means, predict next-cycle spend and rank revenue at risk.
- **Part D – Support Copilot:** ticket classification, validated extraction, a policy question-answering assistant and retention briefs, all through the offline `mock_llm.py`.

`generate_data.py` and `mock_llm.py` are the supplied files and are used unmodified.

Environment: Python 3.12.10, pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, joblib 1.6.0 (full list in `requirements.txt`).

## Reproduce

Run these from the repository root with Python 3.11 or 3.12 (Windows PowerShell shown; on macOS/Linux activate with `source .venv/bin/activate`).

1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python src/audit_raw.py`
6. `python src/clean_subscribers.py`
7. `python src/clean_recharges.py`
8. `python src/store_and_query.py`
9. `python src/b1_b2_split_and_leakage.py`
10. `python src/b3_preprocess.py`
11. `python src/b4_baselines.py`
12. `python src/b5_tune.py`
13. `python src/b6_threshold.py`
14. `python src/b7_explain_save.py`
15. `python src/c1_kmeans.py`
16. `python src/c2_segments.py`
17. `python src/c3_spend_model.py`
18. `python src/c4_revenue_at_risk.py`
19. `python src/d1_client_demo.py`
20. `python src/d2_classify_tickets.py`
21. `python src/d3_extract_tickets.py`
22. `python src/d4_policy_rag.py` (the first run downloads the all-MiniLM-L6-v2 embedding model, about 90 MB, once)
23. `python src/copilot.py`

## Part A

### Task 1 – Set up and generate

- Virtual environment created with Python 3.12, allowed libraries installed, `requirements.txt` written with `pip freeze`.
- `.gitignore` lists `.env`, `.venv/` and `__pycache__/`.
- `python generate_data.py` prints:

```
generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
```

### Task 2 – Audit of the raw tables

Script: `src/audit_raw.py`. Nothing is changed in this step, the raw files are only read.

**subscribers.csv** – shape (2415, 17)

| Column | dtype | Missing | Missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

| Check | Result |
|---|---|
| Rows | 2,415 |
| Exact duplicate rows | 15 |
| Distinct subscriber_id | 2,400 |
| Blank age | 99 |
| Age outside 10–100 | 6 (values -1, -1, 0, 0, 150, 150) |
| Blank payment_mode | 116 |
| Distinct raw city spellings | 22 |
| Distinct raw auto_renew spellings | 6 (Yes, yes, Y, No, no, N) |
| Blank next_cycle_recharge_inr | 516 |

`age` is read as float64 because of the blanks. The 516 blank next-cycle values are the subscribers who left, so their next recharge never happened.

**recharges.csv** – shape (13055, 6)

| Column | dtype | Missing | Missing % |
|---|---|---|---|
| recharge_id | str | 0 | 0.0 |
| subscriber_id | str | 0 | 0.0 |
| recharge_date | str | 0 | 0.0 |
| amount_inr | str | 0 | 0.0 |
| status | str | 0 | 0.0 |
| channel | str | 0 | 0.0 |

| Check | Result |
|---|---|
| Rows | 13,055 |
| Exact duplicate rows | 60 |
| Distinct recharge_id | 12,995 |
| amount_inr values that are not plain numbers | 366 (e.g. `INR 299`) |
| Distinct raw status spellings | 6 (success, Success, SUCCESS, failed, FAILED, pending) |
| Rows whose subscriber_id is not in subscribers.csv | 10 (TP09000 to TP09009) |

`amount_inr` comes in as text because of values like `INR 299`, and `recharge_date` is still text at this point.

### Task 3 – Clean subscribers

Script: `src/clean_subscribers.py`, output `data/clean/subscribers.csv`.

| Rule | What it does | Changed |
|---|---|---|
| Remove exact duplicates | `drop_duplicates()` on all columns | 15 rows removed (2,415 → 2,400) |
| Standardise city | trim spaces, lower-case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad, then title case | 892 values |
| Standardise auto_renew | Y / yes → Yes, N / no → No | 695 values |
| Impossible ages | age below 10 or above 100 set to missing | 6 values |

Result after cleaning:

| City | Subscribers |
|---|---|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

- auto_renew: No 1,355, Yes 1,045
- Missing age: 104 (99 blank + 6 impossible ages, minus 1 that was in a duplicate row)
- Missing payment_mode: 114 (116 before, 2 of them were in duplicate rows)
- Churned: 514 of 2,400 (21.42%)

No missing value was filled. Filling age or payment_mode here would use the whole dataset, including rows that later become the test set, so imputation is left to the Part B pipeline where it is fitted on training rows only.

### Task 4 – Clean recharges

Script: `src/clean_recharges.py`, outputs `data/clean/recharges.csv` and `data/clean/plans.csv` (plans copied unchanged). It reads the clean subscribers from Task 3, so it runs after it.

| Rule | What it does | Changed |
|---|---|---|
| Remove exact duplicates | `drop_duplicates()` on all columns | 60 rows removed (13,055 → 12,995) |
| Remove unknown subscribers | keep only rows whose subscriber_id is in the clean subscribers table | 10 rows removed (12,995 → 12,985) |
| Lower-case status | `str.lower()` | 5,099 values |
| Convert amount_inr to numbers | `pd.to_numeric`; values that fail (text like `INR 498`) are rebuilt as that subscriber's monthly_recharge_inr | 364 values rebuilt |
| Parse recharge_date | `pd.to_datetime` with format `%Y-%m-%d` | all 12,985 rows (2025-10-01 to 2026-03-28) |

The audit found 366 text amounts; 2 of them were in duplicate rows, so 364 are left to rebuild.

Result after cleaning:

| Status | Rows |
|---|---|
| success | 11,442 |
| failed | 1,422 |
| pending | 121 |

- Rows: 12,985
- Total successful recharge amount: INR 6,457,573

Rebuilding a text amount is not filling a missing value: the amount was present, only written as text, and the subscriber's monthly recharge is the same number without the `INR` prefix. Nothing else was filled in Part A.

### Task 5 – Store and query

Script: `src/store_and_query.py`. It writes the three clean tables to `data/tataplay.db` with `DataFrame.to_sql` (subscribers 2,400 rows, recharges 12,985, plans 6), then reads the four queries from `sql/queries.sql` and runs them with `pd.read_sql_query`. All queries use only successful recharges.

**Q1 – Revenue by plan**

| plan_name | revenue (INR) | avg amount (INR) | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas check: merging successful recharges with subscribers and plans and grouping by plan_name gives Premium sum 1,471,199, mean 860.35 and 339 distinct subscribers, the same as the SQL row.

**Q2 – Subscribers who never successfully recharged**

76 subscribers, of whom 68 have tenure_months = 0 (they joined too recently to have a recharge cycle in the window).

The success filter is put in the `ON` clause of the LEFT JOIN, so every subscriber is kept and the ones with no successful recharge get NULL in the recharge columns. An INNER JOIN only returns subscribers that have a matching successful recharge row, so these 76 would simply not appear in the result and nothing would warn us that they are missing.

**Q3 – Ranking within a city**

Subscribers with RANK() = 1:

| City | RANK() = 1 | ROW_NUMBER() = 1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use RANK(), because tied subscribers spent exactly the same and all deserve rank 1, while ROW_NUMBER() keeps only one of them and drops the rest just because of their ID, and DENSE_RANK() does not skip numbers after a tie (Kolkata's next spender gets 2 instead of 3), so as soon as the list goes beyond the first place ("top 3") it pulls in more subscribers than there really are top spenders.

**Q4 – Running total for TP00010**

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows, ending at INR 2,490.

## Part B

Shared code: `src/features.py` holds the feature lists, the recharge-feature function `build_features`, the split and the preprocessing `ColumnTransformer`. Part B scripts and the Part D copilot both import it, so the features are built the same way everywhere.

### Task 1 – Frame the problem

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether the retention desk contacts a subscriber with a retention offer before the April 2026 cycle. |
| Who acts and what do they do differently? | The retention desk. Subscribers flagged as likely to churn get a call and an offer (discount, free add-on or auto-renew help); the rest are left alone. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed) |
| Number, category or absent? | A category (binary classification, 0 or 1). |
| What does a wrong prediction cost? | Missing a subscriber who then leaves (false negative): INR 1,200 of lost revenue. Offering a deal to a subscriber who would have stayed (false positive): INR 300. A miss costs four times more than a needless offer. |

Class balance: 514 of 2,400 subscribers churned (21.42%), 1,886 stayed.

### Task 2 – Modelling table, split and leakage

**(a) Modelling table.** Three recharge features are computed from the clean recharges as of 2026-03-31 and joined to each subscriber:

- `n_success_6m` – number of successful recharges
- `n_failed_6m` – number of failed recharges
- `recency_days` – days from 2026-03-31 to the last successful recharge

Subscribers with no recharge rows (68) get 0 for both counts. `recency_days` is missing for 76 subscribers (no successful recharge, the same 76 as Part A Q2) and is left missing for the pipeline's imputer.

Features used: 12 numeric (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical (city, plan_id, payment_mode, auto_renew).

**(b) Split.** First 20% is held out as the test set (`test_size=0.2, stratify=y, random_state=42`), then the rest is split into train and validation (`test_size=0.25, stratify=y_rest, random_state=42`).

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The training set is used to fit the preprocessing and the models, the validation set to compare models and pick the alert threshold, and the test set is touched only once at the very end, after the model and threshold are fixed, to get an honest final score.

**(c) Leakage.** Looking at the "Known when" column of the data dictionary, two columns do not exist at prediction time (2026-03-31) and must never be features:

- `closure_request_logged` – recorded while the subscriber is leaving, in the label window
- `next_cycle_recharge_inr` – known only after the next cycle completes (blank exactly when the subscriber left)

Experiment: `RandomForestClassifier(n_estimators=100, random_state=42)` in the same pipeline, once with these two columns added (closure_request_logged as categorical, next_cycle_recharge_inr as numeric with its blanks left for the median imputer) and once without. Scores on the validation set:

| Features | Accuracy | Churn-class F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without them | 0.823 | 0.514 |

The leaky model looks almost perfect only because those two columns are written down after the subscriber has already decided to leave, so it is reading the answer rather than predicting it. On 2026-03-31, when the retention desk actually needs the prediction, neither column exists yet, so the model could not even be run and its 0.96 F1 would never be seen in practice.

### Task 3 – Preprocess without leakage

One `ColumnTransformer` (`make_preprocessor` in `src/features.py`):

- numeric columns: `SimpleImputer(strategy="median")` then `StandardScaler()`
- categorical columns: `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")`

It is fitted on the 1,440 training rows only, and every later model is a `Pipeline` that contains it, so validation and test rows are only ever transformed with what was learned from training rows. Script: `src/b3_preprocess.py`.

| Check | Value |
|---|---|
| Output columns | 31 (12 numeric + 7 city + 6 plan + 4 payment mode + 2 auto-renew) |
| Median age learned by the imputer | 38.0 |
| tenure_months mean learned by the scaler (train rows) | 22.65 |
| tenure_months mean on all 2,400 subscribers | 22.46 |

The two means differ because the scaler only saw the 1,440 training subscribers, which are a random 60% sample and not the whole population; this small gap is exactly the information about validation and test rows that we are keeping out of the preprocessing.

Missing values after the transform (checked in code with `np.isnan`):

| Set | Missing before | Missing after |
|---|---|---|
| Train | 171 | 0 |
| Validation | 63 | 0 |
| Test | 60 | 0 |

### Task 4 – Baseline, simple models and overfitting

Script: `src/b4_baselines.py`. Every model is a `Pipeline` of the Task 3 preprocessor and the estimator, fitted on the training rows and scored on the validation rows.

| Model (validation set) | Accuracy | Precision | Recall | Churn F1 |
|---|---|---|---|---|
| Majority baseline (always "stays") | 0.785 | – | 0 | 0.000 |
| LogisticRegression(max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 |

The baseline already gets 78.5% accuracy without finding a single churner, which is why accuracy alone is not a useful score here and the churn-class F1 is used instead.

| Model | Train accuracy | Validation F1 |
|---|---|---|
| DecisionTreeClassifier(random_state=42), no depth limit | 1.000 | 0.459 |
| RandomForestClassifier(n_estimators=100, random_state=42) | 1.000 | 0.514 |

Decision tree `max_depth` sweep:

| max_depth | Train accuracy | Validation F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Validation F1 is best at depth 6 (0.545). After that, training accuracy keeps climbing to 0.957 while validation F1 drops to 0.440, so the widening gap shows the tree is memorising the training subscribers instead of learning patterns that carry over to new ones. A tree is built greedily, picking the best split at each node for the rows in front of it, so as it gets deeper each split is chosen on fewer and fewer rows and starts fitting their noise; with no depth limit it keeps going until every training row is classified correctly, which is the 1.000 train accuracy above.

### Task 5 – Tune with cross-validation

Script: `src/b5_tune.py`. `GridSearchCV(..., scoring="f1")` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, fitted on the 1,440 training rows only (validation and test rows are not used). The two best pipelines are saved to `outputs/tuned_models.joblib` for Task 6.

| | Logistic regression | Random forest (random_state=42) |
|---|---|---|
| Grid | C ∈ {0.01, 0.1, 1, 10, 100} | n_estimators ∈ {50, 100, 150}, max_depth ∈ {3, 4, 5, 6, 8}, max_features ∈ {3, 4, 5} |
| Combinations | 5 | 45 |
| Model fits (combinations × 5 folds) | 25 | 225 |
| Best parameters | C = 100 | max_depth = 8, max_features = 5, n_estimators = 100 |
| Best mean CV F1 | 0.507 | 0.439 |
| Std of CV F1 across folds | 0.035 | 0.061 |

Logistic regression for every C: 0.01 → 0.415, 0.1 → 0.500, 1 → 0.503, 10 → 0.505, 100 → 0.507, so every C ≥ 0.1 is within 0.01 of the best.

Logistic regression is the more consistent model: its F1 is higher and its spread across the five folds is about half that of the random forest (0.035 vs 0.061). That matters because each fold is a different group of subscribers, and a model whose score jumps around between folds is more likely to disappoint on the next month's subscribers than one that scores about the same on every group.

### Task 6 – Choose the alert threshold by cost, then test once

Script: `src/b6_threshold.py`. Cost of a threshold = 1,200 × (missed churners) + 300 × (needless offers).

**Step 1 – validation set only.** Churn probabilities from `predict_proba` of each tuned model, thresholds 0.10 to 0.90 in steps of 0.05:

| Threshold | Logistic regression cost (INR) | Random forest cost (INR) |
|---|---|---|
| 0.10 | 65,400 | 76,800 |
| 0.15 | 61,200 | 63,600 |
| 0.20 | **56,400** | 55,800 |
| 0.25 | 60,600 | 54,300 |
| 0.30 | 61,500 | **53,100** |
| 0.35 | 62,400 | 58,800 |
| 0.40 | 63,900 | 58,200 |
| 0.45 | 66,600 | 66,000 |
| 0.50 | 72,300 | 75,600 |
| 0.55 | 75,300 | 89,700 |
| 0.60 | 79,500 | 100,500 |
| 0.65 | 80,400 | 107,100 |
| 0.70 | 85,800 | 109,200 |
| 0.75 | 88,500 | 118,800 |
| 0.80 | 91,800 | 122,400 |
| 0.85 | 98,400 | 122,400 |
| 0.90 | 109,200 | 123,600 |

Cheapest threshold on my validation curve: random forest 0.30 (INR 53,100), logistic regression 0.20 (INR 56,400). Both are well below 0.5 because a missed churner costs four times as much as a needless offer, so it pays to flag more subscribers. The thresholds and costs are saved in `outputs/selected_model.json`.

**Step 2 – test set, used once** with those thresholds:

| | Random forest (0.30) | Logistic regression (0.20) | No action | Offer everybody |
|---|---|---|---|---|
| True negatives | 310 | 275 | | |
| False positives | 67 | 102 | | |
| False negatives | 29 | 17 | | |
| True positives | 74 | 86 | | |
| Precision | 0.525 | 0.457 | | |
| Recall | 0.718 | 0.835 | | |
| F1 | 0.607 | 0.591 | | |
| Total cost (INR) | 54,900 | 51,000 | 123,600 | 113,100 |

**Selected model: random forest (threshold 0.30).** It had the lower cost on the validation set (INR 53,100 vs 56,400), and the choice is made on validation, not on the test result; on the test set logistic regression happens to come out a little cheaper, but picking it for that reason would be using the test set to choose the model. The random forest is harder to explain to the retention desk than logistic regression, where each feature has one coefficient with a clear plus or minus sign, but its feature importances (Task 7) still give the desk a ranked list of what drives a flag, led by support calls. The difference between the two on validation is small, so if the desk insists on a simple "this raises risk, this lowers it" explanation, logistic regression would be an acceptable fallback with almost the same cost.

Test-set bars for the selected model:

| Bar | Required | Random forest |
|---|---|---|
| Cost | ≤ INR 74,160 (60% of no action) | INR 54,900 (44%) |
| Recall | ≥ 0.55 | 0.718 |
| F1 | ≥ 0.50 | 0.607 |

The brief's reference is a validation cost of INR 51,900 and test counts 311 / 66 / 29 / 74 for the random forest; my run gives INR 53,100 and 310 / 67 / 29 / 74 with the same threshold, which is within the stated tolerance.

### Task 7 – Explain, persist and score

Script: `src/b7_explain_save.py`.

**(a) What drives the prediction.** Top five random-forest feature importances (names from `get_feature_names_out()`):

| Feature | Importance | Business reading |
|---|---|---|
| num__support_calls_90d | 0.196 | Subscribers who keep calling support are the clearest sign of someone about to leave. |
| num__recency_days | 0.091 | The longer since the last successful recharge, the more the subscriber has already drifted away. |
| num__tenure_months | 0.082 | New subscribers leave more easily than long-standing ones. |
| num__n_success_6m | 0.079 | Fewer successful recharges in six months means a weaker payment habit. |
| num__hd_hours_per_week | 0.067 | People who watch a lot get more value from the plan and are less likely to cancel. |

Logistic regression (tuned, C = 100) coefficients on the standardised features:

| Feature | Coefficient | Business reading |
|---|---|---|
| support_calls_90d | +1.07 | Each extra support call raises churn risk, the strongest single effect. |
| tenure_months | −0.51 | Longer tenure lowers risk; loyal subscribers stay. |
| n_failed_6m | +0.21 | Failed recharges raise risk; payment trouble often turns into cancellation. |
| recency_days | +0.27 | A long gap since the last successful recharge raises risk. |
| auto_renew = No | +0.29 | Subscribers without auto-renew have to choose to pay every month, so they are more likely to stop. |

**(b) Persist.** The selected random-forest pipeline (preprocessing + model) is saved with `joblib.dump` to `outputs/churn_model.joblib`, reloaded with `joblib.load`, and the reloaded pipeline gives exactly the same test probabilities and predictions as the original (`np.array_equal` is True for both).

**(c) Scores.** `outputs/test_scores.csv` has one row per test subscriber (480 rows) with columns subscriber_id, churn_probability, churned.

**(d) No test rows were seen during fitting or choosing.** No imputer, scaler, encoder, model or threshold search saw test rows. The sets were used in this order:

1. **Train (1,440 rows)** – fit the preprocessing and every model; all grid searches and cross-validation folds (Task 5) run inside these rows only.
2. **Validation (480 rows)** – compare models (Tasks 2c, 4), build the cost curve, choose each model's threshold and select the final model (Task 6).
3. **Test (480 rows)** – used once, at the end of Task 6, with the model and threshold already fixed; Task 7 only re-scores the same test rows to write `test_scores.csv` and check that the saved model reproduces them.

## Part C

### Task 1 – Cluster with K-means

Script: `src/c1_kmeans.py`. All 2,400 clean subscribers, three columns (tenure_months, hours_watched_per_week, monthly_recharge_inr) standardised with `StandardScaler`, then `KMeans(n_clusters=K, n_init=10, random_state=42)` for K = 2 to 8.

| K | Inertia | Drop from previous K | Silhouette |
|---|---|---|---|
| 2 | 3728.2 | – | 0.420 |
| 3 | 2813.0 | 915.2 | 0.346 |
| 4 | 2193.9 | 619.1 | 0.340 |
| 5 | 1781.1 | 412.8 | 0.343 |
| 6 | 1502.5 | 278.6 | 0.344 |
| 7 | 1292.8 | 209.7 | 0.364 |
| 8 | 1191.4 | 101.4 | 0.336 |

**Reading the elbow.** The big drops in inertia come from K = 2 → 3 (915) and 3 → 4 (619); after K = 4 each extra cluster buys less and less (413, 279, 210, 101), so the bend of the curve is around K = 4.

**Chosen K = 4.** Silhouette is almost flat across 3, 4 and 5 (0.346, 0.340, 0.343), so it does not separate them; the elbow points to 4, and four groups give the retention desk segments it can act on (new subscribers who are still deciding, budget, family-sized plans and high-paying heavy viewers), which three groups would mix together and five would start to split without a clear business difference.

Inertia is the total squared distance of each subscriber to its own centroid, so adding clusters can only make it smaller: with K = 8 every subscriber has more centroids to be close to, and in the extreme of one cluster per subscriber it would be zero, so a lower inertia at K = 8 does not mean better segments. K = 2 has the best silhouette because cutting the data into two very broad groups (888 long-standing heavy viewers on expensive plans versus 1,512 lighter, cheaper and newer subscribers) gives the cleanest separation, but two segments are too coarse to give different actions. Neither fact alone picks K: inertia always prefers more clusters and silhouette here prefers the fewest, so K is chosen where the elbow, a reasonable silhouette and business usefulness meet.

### Task 2 – Profile, name and assign

Script: `src/c2_segments.py`, output `outputs/segments.csv` (2,400 rows: subscriber_id, segment_id, segment_name). The churn label is used only to describe the segments after they are built, never to build them.

| segment_id | Name | Size | Mean tenure (months) | Mean hours / week | Mean monthly recharge (INR) | Churn rate |
|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22% |
| 1 | Loyal Family | 543 | 34.2 | 22.2 | 560 | 13% |
| 2 | **Premium** (highest mean recharge) | 480 | 34.2 | 33.6 | 942 | 11% |
| 3 | **At-Risk** (highest churn rate) | 784 | 6.3 | 14.9 | 514 | 33% |

| Segment | Recommended action |
|---|---|
| Premium | Protect with priority service and early access to new HD and sports content. |
| At-Risk | Onboarding calls and help with auto-renew in the first months, before the habit forms. |
| Budget Light Viewers | Keep the price low; suggest a cheaper pack instead of letting them cancel. |
| Loyal Family | Reward loyalty with add-on packs and family bundles to keep them engaged. |

The segment numbers 0–3 are only labels given by K-means; they have no order, and a different run could number the same groups differently. The script therefore names segments from their profiles (highest mean recharge → Premium, highest churn → At-Risk, lower spend of the remaining two → Budget Light Viewers, the other → Loyal Family), not from the numbers.

**Assigning a new subscriber by hand** (tenure 4 months, 15 hours per week, monthly recharge INR 520):

1. Scale with the fitted scaler: (−1.206, −0.323, −0.143).
2. Euclidean distance to each centroid:

| Segment | Distance |
|---|---|
| 3 At-Risk | **0.153** |
| 0 Budget Light Viewers | 1.708 |
| 1 Loyal Family | 2.094 |
| 2 Premium | 3.117 |

3. The nearest centroid is At-Risk (0.153; the next nearest is 1.708), and `kmeans.predict` on the same scaled point also returns segment 3, At-Risk, so the hand computation agrees.

### Task 3 – Collinearity and a spend model with Ridge and Lasso

Script: `src/c3_spend_model.py`.

**(a) Correlation of the viewing columns**

| | hours | HD hours | sports hours | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation above 0.9: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921 (sports–channels 0.891 is just below the line). All four columns largely measure the same thing: how much the subscriber watches.

**(b) Spend model.** Only subscribers with churned = 0 (1,886), target next_cycle_recharge_inr, seven features (monthly_recharge_inr, tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d). `train_test_split(test_size=0.2, random_state=42)` gives 1,508 train and 378 test rows. Each model is a pipeline of `StandardScaler` and the regressor; alpha for Ridge and Lasso is chosen with `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100} on the training rows (linear regression's CV R² is from `cross_val_score` with the same 5 folds).

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | – | 0.994 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.994 | 0.993 | 20.16 | 24.70 |
| Lasso(max_iter=10000) | 0.1 | 0.994 | 0.993 | 20.11 | 24.65 |

All three predict next-cycle spend about equally well (within about INR 20 on average); the best Ridge pipeline is saved to `outputs/spend_ridge.joblib` for Task 4.

**(c) Lasso zero coefficients**

| Feature | Linear | Ridge | Lasso |
|---|---|---|---|
| monthly_recharge_inr | 269.90 | 269.90 | 269.60 |
| tenure_months | 0.01 | 0.01 | **0** |
| hours_watched_per_week | −5.19 | −5.18 | **0** |
| hd_hours_per_week | 33.83 | 33.83 | 30.98 |
| sports_hours_per_week | 25.16 | 25.16 | 23.87 |
| channels_watched | 0.98 | 0.98 | **0** |
| support_calls_90d | −1.03 | −1.03 | −0.93 |

Lasso sets tenure_months, hours_watched_per_week and channels_watched exactly to zero. Its penalty charges for every unit of coefficient, so when two features carry almost the same information it is cheaper to keep one with a larger weight than to split the weight across both; hours_watched_per_week and channels_watched add almost nothing once HD and sports hours are in the model (correlation 0.92–0.98), so they are the ones dropped, and tenure_months is dropped because it barely affects spend at all.

**(d) Stability experiment.** Five random 80% subsamples of the training rows (`X_train.sample(frac=0.8, random_state=k)`, k = 0 to 4), each refit with StandardScaler + LinearRegression and StandardScaler + Ridge(alpha=30); the coefficient of hours_watched_per_week on standardised data:

| Subsample k | Linear regression | Ridge (alpha = 30) |
|---|---|---|
| 0 | −5.73 | 13.26 |
| 1 | −1.71 | 15.55 |
| 2 | −4.84 | 13.58 |
| 3 | −7.74 | 13.02 |
| 4 | −4.73 | 13.79 |
| Population std (np.std, ddof=0) | **1.95** | **0.90** |
| Sample std (ddof=1) | 2.17 | 1.00 |

I report the population standard deviation (ddof=0). Ridge's coefficient moves about half as much from one subsample to the next. With correlated features, plain linear regression can trade weight between hours, HD hours and sports hours almost freely and still fit the data, so the individual coefficients jump around between samples and can even get the wrong sign (hours watched gets a negative coefficient here although more viewing means more spend). The predictions stay good, but a single coefficient from such a model should not be read as "the effect of hours watched"; Ridge spreads the weight across the correlated features and gives coefficients that are more stable and more believable.

### Task 4 – Revenue at risk

Script: `src/c4_revenue_at_risk.py`. For all 480 test subscribers from Part B (`outputs/test_scores.csv`), the best Ridge pipeline from Task 3 predicts next-cycle recharge (for every test subscriber, including those who left), and

revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr

The 15 subscribers with the highest revenue at risk are written to `outputs/retention_priority.csv` (subscriber_id, churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr, segment_name, churned).

| subscriber_id | Churn probability | Predicted next recharge (INR) | Revenue at risk (INR) | Segment | Churned |
|---|---|---|---|---|---|
| TP00798 | 0.818 | 973.55 | 795.99 | Premium | 1 |
| TP02346 | 0.727 | 1,012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.583 | 1,194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.532 | 1,298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.705 | 908.66 | 640.20 | At-Risk | 1 |
| TP00453 | 0.576 | 1,037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.689 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.653 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.657 | 784.09 | 515.33 | Loyal Family | 1 |
| TP02317 | 0.443 | 1,116.04 | 494.27 | Premium | 1 |
| TP01548 | 0.366 | 1,320.75 | 483.72 | Premium | 0 |
| TP01015 | 0.402 | 1,195.13 | 480.61 | Premium | 0 |
| TP00834 | 0.651 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.443 | 1,059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.745 | 621.59 | 463.34 | Loyal Family | 1 |

- Total revenue at risk of these 15: INR 8,716.53 (all 480 test subscribers: INR 63,005.15)
- Actually churned: 12 of 15 (80%, against a base rate of 21%)

Ranking by revenue at risk puts high-paying Premium subscribers next to the most likely leavers, so the desk spends its time where the money is, not only where the probability is highest. This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

All language-model calls go through `src/llm_client.py`, which by default calls the offline `mock_llm.py` (no key, no network, no cost).

### Task 1 – A reliable client for the chat API

`call_llm(messages, temperature=0.0, max_tokens=300)` in `src/llm_client.py`:

- builds the headers `Authorization: Bearer …` and `Content-Type: application/json`, and the payload with model `openai/gpt-4o-mini`, the messages, temperature and max_tokens;
- calls `mock_llm.post(mock_llm.URL, headers=…, json=…)` by default;
- returns the text only when the status is 200;
- on 429 waits `BASE_DELAY × 2**n` seconds (BASE_DELAY = 0.05, n = 0, 1, 2) and retries, at most 3 retries, counting each rate-limited response;
- on 400, 401 or 404 raises `LLMError` with the status and message straight away, without retrying;
- prints a note when `finish_reason` is `"length"` (the reply was cut off by max_tokens).

**Live mode.** Setting the environment variable `LLM_MODE=live` makes the same function send the same request with `requests.post` to `https://openrouter.ai/api/v1/chat/completions`, using the key from the environment variable `OPENROUTER_API_KEY` (for example kept in a `.env` file, which is listed in `.gitignore`). No key is written anywhere in the code, and no live call is made in this project; without `LLM_MODE=live` everything uses the mock.

Demonstrations (`src/d1_client_demo.py`, `mock_llm.reset()` before each):

| Demo | Result |
|---|---|
| (a) Request with no Authorization header | 401 |
| (a) Request to a wrong URL | 404 (call_llm raises LLMError, no retry) |
| (b) max_tokens = 3 | reply "I am", finish_reason "length" |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) Same question after "My name is Asha." and an assistant reply in the same messages list | "Your name is Asha." |
| (d) 30 simple calls in a loop | 30 answers, 3 rate-limited responses recovered, 33 calls to post in total |

Demo (c) shows that the model has no memory of its own: it only knows what is in the messages list of the current request, so a chat application has to send the earlier turns again every time.

### Task 2 – Prompt design and few-shot classification

Script: `src/d2_classify_tickets.py`. The classifier is a LangChain chain:

```
ChatPromptTemplate.from_messages([("system", <system prompt>), ("human", "{ticket}")]) | ask_model | StrOutputParser()
```

`ask_model` is a plain Python function that takes the prompt value, turns `.to_messages()` into chat messages (system → system, human → user, ai → assistant) and sends them with `call_llm`. The 146 readable tickets (the four `...` tickets are dropped) are run through three system prompts, with `mock_llm.reset()` before each run:

- **Weak:** `TICKET CLASSIFIER. Classify the ticket.`
- **Strong zero-shot:** `TICKET CLASSIFIER.` + a role (support assistant for a satellite TV company) + the task + exactly the four allowed labels (billing, signal, plan_change, cancellation) + "Respond with only the label" + "Do not create new labels."
- **Few-shot:** the strong prompt plus the 13 examples of `few_shot_examples.csv`, each written as `Ticket: <text>` on one line and `Label: <label>` on the next.

| Prompt | Valid labels (of 146) | Correct | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak | 0 | 0 | 0% | 18 |
| Strong zero-shot | 146 | 123 | 84.25% | 18 |
| Few-shot | 146 | 142 | 97.26% | 18 |

The weak prompt never asks for a bare label, so every reply is a sentence such as "This looks like a cancellation ticket because the customer mentions cancel." and none of them can be used as a label. Results are in `outputs/ticket_classification.csv` (ticket_id, true_category, zero_shot, few_shot).

Tickets the few-shot prompt still gets wrong:

| ticket_id | Text | True | Few-shot |
|---|---|---|---|
| T0041 | My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

All four mention two intents: the real request plus a second topic in passing (a recharge that went fine, a freezing picture as the reason, "I do not want to cancel"), and the classifier picks up the words of the wrong one. I would fix this by adding a few examples of exactly this kind to the few-shot block (a ticket that mentions two topics, labelled with the main request) and by telling the model in the system prompt to label the customer's main request and to ignore topics that are only mentioned as background or negated.

Chain-of-thought prompting (asking the model to reason step by step before giving the label) is worth its extra tokens when the decision needs several steps, for example weighing two intents or applying a policy rule, because writing out the reasoning makes those mistakes less likely. Here the few-shot prompt already reaches 97% with a one-word answer on short tickets, so the extra reasoning text would multiply the token cost for every ticket while fixing only a handful of them.

### Task 3 – Validated structured extraction with retry and graceful failure

Script: `src/d3_extract_tickets.py`. Pydantic model:

```
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool
```

What Pydantic does with three hand-made inputs:

| Input | Result | Field | Error type |
|---|---|---|---|
| urgency = "3" (a string) | accepted, converted to the integer 3 | – | – |
| urgency = 9 | ValidationError | urgency | less_than_equal |
| category = "refund" | ValidationError | category | literal_error |

**Chain.** `prompt | ask_model | PydanticOutputParser(pydantic_object=TicketRecord)`. The system message starts with `TICKET EXTRACTOR` and contains `parser.get_format_instructions()` (inserted with the prompt's `partial` method); the human message is exactly the ticket text. All 150 tickets are processed in file order after `mock_llm.reset()`.

**Retry.** When the parser raises `OutputParserException`, the bad reply is appended as an assistant message and a user message `VALIDATION ERROR: <error text>` is added, and the model is asked again, up to 2 retries. A ticket that still fails is written with status `manual_review` and the run carries on; nothing crashes. Every ticket is written to `outputs/ticket_extractions.jsonl` (ticket_id, status, attempts, record or null).

| Outcome | Tickets |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| manual_review (the four `...` tickets: T0018, T0059, T0104, T0141) | 4 |

First-attempt failures: 32 in total.

| Kind | Count |
|---|---|
| Not valid JSON – reply wrapped in chatty prose ("Sure! Here is the extracted record: …" with single quotes) | 12 |
| Not valid JSON – unreadable ticket ("I am unable to extract anything from this ticket.") | 4 |
| Valid JSON that breaks the schema – urgency 7 | 6 |
| Valid JSON that breaks the schema – category outside the list ("Billing Issue") | 10 |

Rate-limited responses recovered: 23. Among the 146 valid records, 31 have wants_refund = true and 75 have subscriber_id = null (the ticket did not mention an ID).

In production the `manual_review` tickets would go to a queue for a support agent to read and fill in by hand, with the raw text and the model's last reply attached; they would not be dropped or guessed. Here all four are empty `...` tickets, so the agent would also contact the customer to ask what the problem is.

### Task 4 – Retrieval-augmented policy assistant

Code: `src/rag.py` (chunking, vector store, `retrieve`, `answer`) and `src/d4_policy_rag.py` (evaluation).

**(a) Chunking.** `chunk_text(text, size=400, overlap=60)` cuts each policy file into pieces of 400 characters starting at 0, 340, 680, … and only starts a new chunk while `start + overlap < len(text)`, so no chunk is only text the previous one already had.

| File | Characters | Chunks |
|---|---|---|
| cancellation_policy.txt | 664 | 2 |
| plan_change_policy.txt | 752 | 3 |
| recharge_and_refund_policy.txt | 971 | 3 |
| retention_offers_policy.txt | 851 | 3 |
| technical_support_policy.txt | 718 | 2 |
| **Total** | | **13** |

**(b) Embed and store.** In-memory `chromadb.Client()`, one collection with cosine distance (`metadata={"hnsw:space": "cosine"}`), embedding function `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` (the sentence-transformers one, not the ONNX fallback), ids `<file>_<chunk number>` and metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity (1 − cosine distance) and text for the k nearest chunks.

**(c) Retrieval evaluation** on the 16 questions of `policy_eval.csv`:

| Question | Expected file | Top-1 file | Top-1 similarity | Correct file in top 3 |
|---|---|---|---|---|
| My top-up money was deducted … When will I get it back? | recharge_and_refund | recharge_and_refund | 0.637 | yes |
| I paid cash at a shop … How long does that take? | recharge_and_refund | recharge_and_refund | 0.575 | yes |
| I topped up the wrong customer ID … Can the payment be moved? | recharge_and_refund | recharge_and_refund | 0.439 | yes |
| What happens if my automatic payment does not go through? | recharge_and_refund | recharge_and_refund | 0.453 | yes |
| Can I switch to a cheaper pack right away? | plan_change | plan_change | 0.492 | yes |
| How many extra channel packs can I keep at once? | plan_change | plan_change | 0.407 | yes |
| What does it cost to get an HD capable box … Standard plan? | plan_change | plan_change | 0.617 | yes |
| Which discount does a long-term subscriber who is likely to leave get? | retention_offers | retention_offers | 0.612 | yes |
| Can a customer take two offers back to back? | retention_offers | retention_offers | 0.482 | yes |
| My picture keeps breaking up and freezing … do first? | technical_support | technical_support | 0.334 | yes |
| How soon does an engineer visit a Premium customer's home? | technical_support | technical_support | 0.540 | yes |
| What is the fee for not sending the set top box back …? | cancellation | cancellation | 0.576 | yes |
| Who won the cricket world cup final? | – | recharge_and_refund | 0.069 | – |
| Give me a recipe for paneer butter masala. | – | plan_change | −0.047 | – |
| Does the company offer a student discount? | – | retention_offers | 0.295 | – |
| Is international roaming available on the mobile app? | – | plan_change | 0.304 | – |

| Check | Result |
|---|---|
| Answerable questions with the correct file in the top 3 | 12 of 12 |
| Answerable questions with the correct top-1 file | 12 of 12 |
| Top-1 similarity, 12 answerable | 0.334 to 0.637 (mean 0.514) |
| Top-1 similarity, 4 unanswerable | 0.069, −0.047, 0.295, 0.304 |
| Keyword baseline (shared words minus `mock_llm.STOP`, ties to the alphabetically first file), top-1 correct | 9 of 12 |

The questions are worded the way customers talk ("top-up", "money", "cheaper pack", "likely to leave") while the policies use company words ("recharge", "amount", "downgrade", "High risk"), so counting shared words often points at the wrong file, whereas the embedding model places words with the same meaning close together and finds the right file every time. The question closest to being mistaken for an answerable one is "Is international roaming available on the mobile app?" (0.304), followed by "Does the company offer a student discount?" (0.295), because both use the same service vocabulary as the policies (app, plan, discount, offer) even though no policy answers them, while the cricket and recipe questions share nothing with the documents.

**(d) Calibrate and ground.** Lowest answerable top-1 similarity 0.334, highest unanswerable 0.304, midpoint 0.319; I use a rejection threshold of **0.32**. The margin is thin: the two ranges are only 0.03 apart, so a different embedding build or a slightly different question wording could move a borderline question (the freezing-picture question at 0.334 or the roaming question at 0.304) to the wrong side.

`answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model when the best similarity is below 0.32. Otherwise it sends a system message starting with `POLICY ASSISTANT` that tells the model to answer using only the context below and to say it does not have enough information otherwise, and a user message `CONTEXT:` / the three chunks each preceded by `[<file name>]` on its own line and separated by blank lines / `QUESTION:` / the question. It returns the answer and the sources.

| Check (`outputs/rag_eval.csv`) | Result |
|---|---|
| Grounded answers that contain the expected fact | 12 of 12 |
| Unanswerable questions that get the exact fallback sentence | 4 of 4 |
| Ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold) | all 16 questions get the same invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

Without the grounding instruction the model answers confidently with numbers that appear in no policy, which is exactly the hallucination the grounded prompt and the threshold prevent.

**(e) Chunk size.** Rebuilt with size = 200, overlap = 30, for the 12 answerable questions:

| | 400 / 60 | 200 / 30 |
|---|---|---|
| Chunks | 13 | 25 |
| Expected fact inside the top-3 chunks | 12 of 12 | 11 of 12 |
| Grounded answers containing the fact | 12 of 12 | 8 of 12 |

Smaller chunks often cut a policy sentence in half, so the part with the number (for example "within 5 working days") ends up in a different chunk from the part that matches the question, and the retriever brings back the half that sounds right but lacks the fact. Each chunk also carries less surrounding context, so even when the fact is retrieved the sentence around it can be split, and the model picks a fragment that does not contain the full answer.

### Task 5 – The Retention Copilot

Script: `src/copilot.py`, function `build_brief(subscriber_id)`, run for the 15 subscribers of `outputs/retention_priority.csv`. For each subscriber it:

1. reads tenure_months and the number of failed recharges up to 2026-03-31 (n_failed_6m) from `data/tataplay.db` with SQL, and rebuilds the full feature row with `build_features` from `src/features.py`, the same function the Part B scripts use (n_success_6m, n_failed_6m and recency_days are computed from the recharges read with SQL; SQL `None` values are turned into NaN before scoring);
2. takes churn_probability from the priority file, re-scores the subscriber with `outputs/churn_model.joblib` loaded in this script and asserts the two agree to 4 decimals (they do for all 15), and sets risk_band: High if ≥ 0.40, Medium if ≥ 0.20, otherwise Low;
3. reads the segment name from `outputs/segments.csv`;
4. retrieves the top 3 policy chunks for `retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges`;
5. calls the model with a system message starting with `RETENTION BRIEF` (one JSON object only, use only the policy context) and a user message `FACTS:` with subscriber_id, risk_band, tenure_months, failed_recharges_6m (both as integers) and segment, a blank line, then `POLICY CONTEXT:` with the three chunks each preceded by `[<file name>]`;
6. validates the reply with the Pydantic model `RetentionBrief` (subscriber_id, risk_band High/Medium/Low, recommended_action, policy_source) using the same parse-and-retry approach as Task 3, plus my own consistency checks: the returned subscriber_id and risk_band must equal the ones sent, and policy_source must be one of the five policy file names.

Every subscriber's facts and validated brief are written to `outputs/retention_briefs.jsonl`.

| subscriber_id | Probability | Risk band | Tenure | Failed recharges | Segment | Recommended action |
|---|---|---|---|---|---|---|
| TP00798 | 0.818 | High | 13 | 3 | Premium | Auto-renew setup call and 7 day grace extension |
| TP02346 | 0.727 | High | 52 | 4 | Premium | Auto-renew setup call and 7 day grace extension |
| TP02228 | 0.583 | High | 22 | 1 | Premium | Loyalty discount of 15 percent on the next three recharges |
| TP00923 | 0.532 | High | 46 | 1 | Premium | Loyalty discount of 15 percent on the next three recharges |
| TP00986 | 0.705 | High | 0 | 0 | At-Risk | Free add-on pack for 2 months |
| TP00453 | 0.576 | High | 6 | 1 | At-Risk | Free add-on pack for 2 months |
| TP00061 | 0.689 | High | 0 | 0 | At-Risk | Free add-on pack for 2 months |
| TP01620 | 0.653 | High | 5 | 1 | At-Risk | Free add-on pack for 2 months |
| TP00188 | 0.657 | High | 38 | 3 | Loyal Family | Auto-renew setup call and 7 day grace extension |
| TP02317 | 0.443 | High | 34 | 2 | Premium | Loyalty discount of 15 percent on the next three recharges |
| TP01548 | 0.366 | Medium | 34 | 2 | Premium | No retention offer applies; keep monitoring the account |
| TP01015 | 0.402 | High | 16 | 2 | Premium | Loyalty discount of 15 percent on the next three recharges |
| TP00834 | 0.651 | High | 10 | 2 | At-Risk | Free add-on pack for 2 months |
| TP00447 | 0.443 | High | 1 | 0 | At-Risk | Free add-on pack for 2 months |
| TP02113 | 0.745 | High | 50 | 3 | Loyal Family | Auto-renew setup call and 7 day grace extension |

| Summary | Result |
|---|---|
| Valid briefs (Pydantic + consistency checks) | 15 of 15 |
| Risk band | High 14, Medium 1 |
| Auto-renew setup call and grace extension | 4 |
| Loyalty discount of 15 percent | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer applies | 1 |
| policy_source | retention_offers_policy.txt for all 15 |

The brief's reference shows 13 High / 2 Medium and notes that TP01015 sits right on the 0.40 cut-off; on my build its probability is 0.4021, so it is High (14 / 1), and as a High subscriber with 16 months tenure and 2 failed recharges it gets the 15 percent discount. The counts above agree with my own probabilities and with the rule below.

The rule, as written in `retention_offers_policy.txt`, and how many briefs follow each line:

| Condition | Offer | Briefs |
|---|---|---|
| High and 3 or more failed recharges in six months | Auto-renew setup call and 7 day grace extension | 4 |
| Otherwise High with tenure 12 months or more | Loyalty discount of 15 percent on the next three recharges | 4 |
| Otherwise High | Free add-on pack for 2 months | 6 |
| Medium or Low | No retention offer | 1 |

I checked every row of the table against this rule and all 15 follow it.

## Limitations and Next Steps

**Limitations**

1. **Synthetic data.** Every number comes from a generator script with a fixed seed. Real exports would have other kinds of mess, and the relationships the models learned (for example support calls driving churn) are the ones built into the generator, not proven facts about real subscribers.
2. **One time window.** There is a single six-month window and a single churn month (April 2026). The model was never checked on a later month, so I do not know how well it holds up as behaviour and prices change.
3. **A deterministic mock instead of a real model.** All language-model results come from `mock_llm.py`, which follows fixed rules. A real model would make different and less predictable mistakes, so the classification, extraction and RAG numbers here show that the pipeline works, not how a real model would score.
4. **Test-set priority list.** The revenue-at-risk list and the retention briefs use test subscribers whose outcome is already known. It shows the method; it is not a forward-looking evaluation.
5. **Thin retrieval threshold margin.** Answerable and unanswerable questions are only 0.03 apart in similarity, and the threshold was set on the same 16 questions it is reported on, so a new question or a different embedding build could easily land on the wrong side.
6. **Small evaluation sets.** 480 test subscribers, 146 tickets and 16 policy questions are enough to compare methods but small for precise numbers; a few cases can move a percentage noticeably.
7. **Fixed costs.** The INR 1,200 and INR 300 costs are given assumptions; if the real cost of an offer or of a lost subscriber is different, the best threshold moves too.

**Next steps**

- Retrain and check the churn model on several months of data and monitor its precision and recall each month after deployment.
- Run the ticket and policy pipelines against a real model through `LLM_MODE=live` and compare with the mock results.
- Collect more policy questions (including tricky unanswerable ones) to set the retrieval threshold on a separate set from the one it is reported on.
- Add the two-intent examples to the few-shot prompt and measure whether the four remaining ticket errors go away.
- Replace the fixed costs with real numbers from the retention desk and record which offers subscribers actually accept, so the threshold and the offer rules can be tuned on real outcomes.
