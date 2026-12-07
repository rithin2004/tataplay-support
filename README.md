# Tata Play Support

## Overview

This project is a tool for a TV and broadband company. It has four parts, and each one uses the output of the one before. All data is made up, and money is in INR.

| Part | What it does | Main outputs |
|---|---|---|
| A | Clean and store the data | `data/clean/*.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | Predict who will cancel | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | Group subscribers and find revenue at risk | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | Handle tickets and policy questions | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

Python 3.11 with: pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0. `generate_data.py` and `mock_llm.py` are used as given.

## Reproduce

Run these from the project folder, one by one. The first search run downloads a model (about 90 MB).

1. `python -m venv .venv`
2. Activate the environment (`source .venv/bin/activate` on macOS or Linux, `.venv\Scripts\activate` on Windows).
3. `pip install -r requirements.txt`
4. `python generate_data.py` (it should end with `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python data.py`
6. `python churn.py`
7. `python segments.py`
8. `python support.py`
9. `python copilot.py`

Using a real model is optional. Nothing here needs it. To use one, set `LLM_MODE=live` and `LLM_API_KEY`. Otherwise the mock is used.

## Part A

I did not fill missing values here. That happens in Part B, using only the training rows, so the test data stays unseen.

### Audit of the raw tables

`subscribers.csv` has shape (2415, 17). Column types and missing values:

| Column | Data type | Missing | Missing % |
|---|---|---|---|
| subscriber_id | text | 0 | 0.00 |
| city | text | 0 | 0.00 |
| plan_id | text | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | text | 116 | 4.80 |
| auto_renew | text | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | text | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

`recharges.csv` has shape (13055, 6). All six columns load as text because some amounts have words in them. None are blank.

| Column | Data type | Missing | Missing % |
|---|---|---|---|
| recharge_id | text | 0 | 0.00 |
| subscriber_id | text | 0 | 0.00 |
| recharge_date | text | 0 | 0.00 |
| amount_inr | text | 0 | 0.00 |
| status | text | 0 | 0.00 |
| channel | text | 0 | 0.00 |

| Figure | Value |
|---|---|
| Subscriber rows / exact duplicate rows / distinct `subscriber_id` | 2,415 / 15 / 2,400 |
| Blank age / ages outside 10 to 100 | 99 / 6 |
| Blank `payment_mode` | 116 |
| Distinct raw city spellings / raw `auto_renew` spellings | 22 / 6 |
| Blank `next_cycle_recharge_inr` | 516 |
| Recharge rows / exact duplicate rows / distinct `recharge_id` | 13,055 / 60 / 12,995 |
| Amounts that are not plain numbers (for example "INR 498") | 366 |
| Distinct raw status spellings | 6 |
| Recharge rows whose `subscriber_id` is not in `subscribers.csv` | 10 |

### What I cleaned

| Rule | Count |
|---|---|
| Subscribers: exact duplicate rows removed (2,400 remain) | 15 |
| Subscribers: city standardised to seven cities (trim spaces, ignore case; Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi, Hyd to Hyderabad) | 892 values changed |
| Subscribers: `auto_renew` mapped to Yes / No (Y, yes, N, no and so on) | 695 values changed |
| Subscribers: ages outside 10 to 100 turned into missing | 6 |
| Recharges: exact duplicate rows removed | 60 |
| Recharges: rows removed because the subscriber does not exist (12,985 remain) | 10 |
| Recharges: status lower-cased (6 spellings become success, failed, pending) | 5,099 values changed |
| Recharges: `amount_inr` turned into a whole number; text such as "INR 498" rebuilt as that subscriber's `monthly_recharge_inr` | 364 rebuilt (366 before the duplicate and orphan rows were removed) |
| Recharges: `recharge_date` parsed as a date | 12,985 |
| Plans: copied unchanged | 6 rows |

After cleaning:

| Check | Result |
|---|---|
| Subscribers by city | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| `auto_renew` | No 1,355, Yes 1,045 |
| Missing age / missing `payment_mode` | 104 / 114 |
| Churned subscribers | 514 of 2,400 (21.42%) |
| Recharge status | success 11,442, failed 1,422, pending 121 |
| Total successful recharge amount | INR 6,457,573 |

The clean file has 514 blank next recharge values, not 516, because two blanks were in duplicate rows. These 514 are the subscribers who churned.

### The database

I created the three tables with `CREATE TABLE`, added rows with `INSERT`, and read them back with pandas. Blanks are stored as NULL. Tables: plans 6, subscribers 2,400, recharges 12,985. Dates are saved as `yyyy-mm-dd` text. Queries are in `sql/queries.sql` and use successful recharges only.

### Q1: revenue by plan

Revenue for each plan, joining the three tables:

| Plan | Revenue (INR) | Average recharge (INR) | Distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

I checked the Premium row with pandas `groupby` and it matches.

### Q2: subscribers who never successfully recharged

A LEFT JOIN with IS NULL finds 76 subscribers, and 68 of them have zero tenure. With an INNER JOIN, a subscriber with no successful recharge has nothing to join to. All 76 would be dropped.

### Q3: ranking within a city

Each subscriber's total, ranked three ways inside their city.

| City | Subscribers with RANK() = 1 | Subscribers with ROW_NUMBER() = 1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

The first four Kolkata rows:

| Subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

I would use `ROW_NUMBER()` because it gives exactly one top spender per city, while `RANK()` and `DENSE_RANK()` give tied people the same first place.

### Q4: running total for TP00010

| Recharge | Date | Amount (INR) | Running total (INR) |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

This part uses the clean data from Part A. Its test scores are used in Part C, and the saved model is used in Part D.

### 1. Framing the problem

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers should get a retention offer before they cancel in April 2026. |
| Who acts, and what do they do differently? | The retention team calls the riskiest subscribers with a suitable offer, instead of waiting for them to ask to close. |
| What is the exact target column? | `churned` |
| Is the target a number, a category or absent? | It is a category (cancelled or stayed), so this is classification. |
| What does a wrong prediction cost? | Missing someone who leaves costs INR 1,200. Giving an offer to someone who would stay costs INR 300. |

Class balance: 514 of 2,400 subscribers churned (21.42%).

### 2. Modelling table, split and leakage

I added three recharge features up to 2026-03-31: `n_success_6m`, `n_failed_6m` and `recency_days` (days since the last successful recharge). Subscribers with no recharge rows get 0 for both counts. `recency_days` is missing for 76 subscribers (the same 76 who never recharged successfully). The twelve numeric features are `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m` and `recency_days`; the four categorical features are `city`, `plan_id`, `payment_mode` and `auto_renew`.

I split twice: 20% for test, then 25% of the rest for validation (stratified, seed 42).

| Set | Rows | Churners | Purpose |
|---|---|---|---|
| Train | 1,440 | 308 | Learn and tune the models. |
| Validation | 480 | 103 | Pick the model and threshold. |
| Test | 480 | 103 | Used once for the final result. |

`closure_request_logged` is recorded while someone is leaving, and `next_cycle_recharge_inr` is known only later, so I use neither. To check the effect, I trained a random forest with and without them:

| Features | Accuracy | Churn-class F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without them | 0.823 | 0.514 |

These columns already tell us the answer. They will not exist when we actually predict, so the high score is fake. The real score is the second row, about 0.82 accuracy and 0.51 F1.

### 3. Preprocessing without leakage

Numbers get the median for blanks and are then scaled. Categories get the most common value and are one-hot encoded. All of it is learned from training rows only.

| Item | Value |
|---|---|
| Output columns | 31 |
| Median age learned by the imputer (training rows) | 38.0 |
| Mean `tenure_months` learned by the scaler (training rows) | 22.65 |
| Mean `tenure_months` of all 2,400 subscribers | 22.46 |
| Missing values left after the transform | 0 |

The scaler only saw the 1,440 training rows, not all 2,400.

### 4. Baseline, simple models and overfitting (validation set)

| Model | Accuracy | Precision | Recall | Churn F1 | Training accuracy |
|---|---|---|---|---|---|
| Majority class (always "stays") | 0.785 | not defined | 0.000 | 0.000 | not applicable |
| `LogisticRegression(max_iter=1000)` | 0.833 | 0.646 | 0.495 | 0.560 | not reported |
| Unrestricted `DecisionTreeClassifier(random_state=42)` | not reported | not reported | not reported | 0.459 | 1.000 |
| Default `RandomForestClassifier(n_estimators=100, random_state=42)` | not reported | not reported | not reported | 0.514 | 1.000 |

Decision tree depth sweep:

| max_depth | Training accuracy | Validation F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

After depth 6, training accuracy keeps rising but validation F1 drops, so the tree is memorising. A tree picks the best split at each step and keeps going, so it ends up fitting noise.

### 5. Tuning with cross-validation (training rows only)

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `GridSearchCV(scoring="f1")`.

| Model | Grid | Combinations | Model fits | Best settings | Mean CV F1 | Std |
|---|---|---|---|---|---|---|
| Logistic regression | C in {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | 0.507 | 0.035 |
| Random forest | n_estimators {50, 100, 150} x max_depth {3, 4, 5, 6, 8} x max_features {3, 4, 5} | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 | 0.061 |

Every C from 0.1 upward is within 0.01 of the best. The mean and spread come from cross-validation on the same folds.

Logistic regression varies less across folds (0.035 vs 0.061). This matters because a steady model is easier to trust on new data.

### 6. Alert threshold chosen by cost, then one test evaluation

Cost at each threshold = 1,200 x missed + 300 x needless offers:

| Threshold | Logistic cost (INR) | Random forest cost (INR) |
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

On validation, the cheapest threshold is 0.20 for logistic regression and 0.30 for random forest.

| | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| Logistic regression (threshold 0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| Random forest (threshold 0.30) | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| No action (nobody gets an offer) | | | | | | | | 123,600 |
| Offer everybody | | | | | | | | 113,100 |

I chose random forest because it had the lower validation cost (INR 53,100 vs 56,400). It can catch patterns like many support calls with no auto-renew. It is harder to explain than logistic regression, so I show its most important features. Logistic regression did slightly better on test cost, but I did not choose using the test set. On test it meets all targets: cost INR 54,900 (44% of doing nothing), recall 0.718, F1 0.607.

### 7. Explanation, saved model and scores

Top five features of the tuned random forest:

| Feature | Importance | Business reading |
|---|---|---|
| `support_calls_90d` | 0.196 | Unhappy customers call more. |
| `recency_days` | 0.091 | They have gone quiet. |
| `tenure_months` | 0.082 | New users leave more. |
| `n_success_6m` | 0.079 | Weaker paying habit. |
| `hd_hours_per_week` | 0.067 | Getting little value. |

Logistic regression coefficients (on scaled features):

| Feature | Coefficient | Business reading |
|---|---|---|
| `support_calls_90d` | +1.075 | Calls push churn up. |
| `tenure_months` | -0.511 | Loyalty pushes it down. |
| `n_failed_6m` | +0.211 | Failures push it up. |
| `recency_days` | +0.273 | Silence pushes it up. |

I saved the model with joblib, and after reloading it gives the same predictions. `test_scores.csv` has the 480 test subscribers and their scores.

The test rows were not used for any fitting or choosing. I used train first, then validation, then test once. Filling, scaling, encoding and threshold picking never used test data.

## Part C

This part uses the clean subscribers and the test scores from Part B. Its segments and priority list are used in Part D.

### 1. K-means: choosing K

I used tenure, weekly hours and monthly recharge for all 2,400 subscribers, scaled them, and ran K-means for K from 2 to 8.

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

Inertia falls by 915, 619, 413, 279, 210 and 101 as K goes up. The curve bends gently around 3 to 4, with no sharp elbow.

K = 8 has lower inertia than K = 2 because more centres are always closer to the points. K = 2 has the best silhouette because the data splits cleanly into two big groups. So neither one alone can decide K.

I chose K = 4. The silhouette is almost the same for 3, 4 and 5, inertia still drops well from 3 to 4, and each of the four groups can get its own action.

### 2. Segment profiles, names and actions

Churn is only used to describe the groups, not to make them. The group numbers have no order.

| Segment id | Name | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---|---|---|---|---|---|---|---|
| 3 | At-Risk | 784 | 6.3 | 14.9 | 513.5 | 32.8% | Call early and set up auto-renew with an offer. |
| 2 | Premium | 480 | 34.2 | 33.6 | 942.3 | 10.6% | Give loyalty perks and priority support. |
| 1 | Regular | 543 | 34.2 | 22.2 | 559.7 | 13.4% | Suggest HD and sports packs. |
| 0 | Budget | 593 | 23.6 | 7.1 | 301.3 | 22.4% | Keep prices low and suggest content they like. |

Premium has the highest recharge and At-Risk the highest churn.

### 3. Assigning a new subscriber by hand

New subscriber: tenure 4 months, 15 hours per week, monthly recharge INR 520. Scaled with the fitted scaler: (-1.206, -0.323, -0.143). I measured straight-line distance to each group centre.

| Segment | Distance to the centroid |
|---|---|
| 3 At-Risk | 0.154 |
| 0 Budget | 1.708 |
| 1 Regular | 2.095 |
| 2 Premium | 3.117 |

By hand, the new subscriber is closest to At-Risk (distance 0.154, next 1.708), and `kmeans.predict` gives the same group. I took each centre as the average of its group, which matches the model's centres to about 0.002. `segments.csv` lists every subscriber's group.

### 4. Collinearity

Correlation of the four viewing columns:

| | hours | HD hours | sports hours | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Five pairs are above 0.9. Only sports hours and channels, at 0.891, is below.

Pairs above 0.9: hours and HD hours 0.979, hours and sports hours 0.947, hours and channels 0.938, HD hours and sports hours 0.927, HD hours and channels 0.921.

### 5. Spend model: linear regression, Ridge and Lasso

Only subscribers who stayed have a next recharge, so I used those 1,886 and split them 1,508 for training and 378 for testing. Features: `monthly_recharge_inr`, `tenure_months`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched` and `support_calls_90d`; the target is `next_cycle_recharge_inr`. Each model scales first, and alpha is picked by 5-fold search.

| Model | Best alpha | CV R2 | Test R2 | Test MAE (INR) | Test RMSE (INR) |
|---|---|---|---|---|---|
| Linear regression | not applicable | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso (`max_iter=10000`) | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso dropped tenure, hours and channels. The others are `monthly_recharge_inr` 269.60, `hd_hours_per_week` 30.98, `sports_hours_per_week` 23.87 and `support_calls_90d` -0.93. Lasso charges a penalty for every coefficient. When columns say almost the same thing, keeping one is enough, so the extra ones go to zero.

I refit five times on random 80% samples and compared the hours coefficient:

| k | Linear regression | Ridge (alpha = 30) |
|---|---|---|
| 0 | -5.731 | 13.260 |
| 1 | -1.712 | 15.554 |
| 2 | -4.839 | 13.581 |
| 3 | -7.736 | 13.024 |
| 4 | -4.733 | 13.786 |
| Population standard deviation (ddof = 0) | 1.945 | 0.896 |

Using ddof = 1 gives 2.175 and 1.001.

The hours coefficient changes much more with plain linear regression (1.945) than with Ridge (0.896). With related columns, one coefficient on its own should not be trusted, even though predictions are good.

### 6. Revenue at risk

Using Ridge (alpha = 0.01), I predicted the next recharge for all 480 test subscribers, even those who left. I multiplied it by `churn_probability` and saved the top 15 in `outputs/retention_priority.csv`:

| Subscriber | Churn probability | Predicted next recharge (INR) | Revenue at risk (INR) | Segment | Churned |
|---|---|---|---|---|---|
| TP00798 | 0.818 | 973.56 | 796.00 | Premium | 1 |
| TP02346 | 0.727 | 1,012.07 | 735.80 | Premium | 1 |
| TP02228 | 0.583 | 1,194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.532 | 1,298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.705 | 908.66 | 640.20 | At-Risk | 1 |
| TP00453 | 0.576 | 1,037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.689 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.653 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.657 | 784.09 | 515.33 | Regular | 1 |
| TP02317 | 0.443 | 1,116.05 | 494.27 | Premium | 1 |
| TP01548 | 0.366 | 1,320.75 | 483.71 | Premium | 0 |
| TP01015 | 0.402 | 1,195.13 | 480.60 | Premium | 0 |
| TP00834 | 0.651 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.443 | 1,059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.745 | 621.59 | 463.35 | Regular | 1 |

Together they carry INR 8,716.53, and 12 of them did churn.

These are test subscribers whose outcome we already know, so this only shows how the method works, not future performance.

## Part D

This part is the support helper. It uses the supplied offline model, so no key or payment is needed. Only the embedding model is downloaded once. Embeddings: `all-MiniLM-L6-v2` through SentenceTransformer.

### 1. Chat client (`llm_client.py`)

`call_llm` sends the request and returns the text. If rate limited, it waits and retries up to 3 times. For 400, 401 or 404 it stops with an error, and it notes cut-off replies.

Setting `LLM_MODE=live` switches to a real model, with the key read from `LLM_API_KEY`. I made no live calls and stored no key.

Demonstrations (`support.py`, with `mock_llm.reset()` before each):

| Demonstration | Result |
|---|---|
| (a) A request with no Authorization header | status 401 |
| (a) A request to a wrong URL | status 404 |
| A call with an empty message list through `call_llm` | 400, no retry |
| (b) `max_tokens=3` | `finish_reason` is `length`; `call_llm` returns "I am" and prints the note |
| (c) "What is my name?" asked alone | "I do not know your name." |
| (c) The same question sent together with the earlier turn "My name is Asha." and an assistant reply | "Your name is Asha." It only knows what we send. |
| (d) 30 simple calls after a reset | exactly 3 rate-limited responses, all recovered by the retry, using 33 requests in total |

### 2. Prompt design and few-shot classification (`support.py`)

I ran the 146 readable tickets through three prompts: weak, zero-shot and few-shot.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak ("TICKET CLASSIFIER. Classify the ticket.") | 0 of 146 | 0 | 0.00% | 18 |
| Strong zero-shot (role, task, exactly four labels, "reply with only the label", no new labels) | 146 of 146 | 123 | 84.25% | 18 |
| Few-shot (the strong prompt plus the 13 examples in the form `Ticket: ...` / `Label: ...`) | 146 of 146 | 142 | 97.26% | 18 |

The weak prompt replies in a full sentence, so none of its answers count as a label. `outputs/ticket_classification.csv` holds `ticket_id`, `true_category`, `zero_shot` and `few_shot`.

The four tickets that the few-shot prompt still gets wrong:

| Ticket | True | Predicted | Text |
|---|---|---|---|
| T0041 | plan_change | billing | "...My last recharge went through fine, now I want to move to the Premium plan." |
| T0094 | cancellation | signal | "I want to cancel my subscription because the picture keeps freezing." |
| T0110 | signal | cancellation | "...I do not want to cancel, but there is no signal since last night." |
| T0136 | signal | cancellation | "...I do not want to cancel, but there is no signal since last night. Please help." |

Each ticket mentions two problems, and the model picked the wrong one. I would add examples of mixed tickets to the prompt. I would also tell the model to label what the customer is actually asking for.

Chain-of-thought is worth the extra tokens when a task needs several steps of reasoning. Here it is a single choice and few-shot already gets 97%, so it is not needed.

### 3. Ticket details (`support.py`)

Each record has ID, category, urgency (1 to 5) and refund. Three test inputs:

| Input | Result |
|---|---|
| `urgency="3"` (text) | converted to the integer 3 |
| `urgency=9` | `ValidationError` on the field `urgency`, error type `less_than_equal` |
| `category="refund"` | `ValidationError` on the field `category`, error type `literal_error` |

Each ticket is turned into a checked record. If the reply is wrong, the error is sent back and it retries twice. If it still fails, it goes to manual review without stopping the run. `outputs/ticket_extractions.jsonl` has one line per ticket with `ticket_id`, `status`, `attempts` and the record (or null).

| Outcome | Tickets |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` (the four tickets that contain only "...") | 4 |
| Rate-limited responses recovered | 23 |
| Among the 146 valid records: `wants_refund` true | 31 |
| Among the 146 valid records: null `subscriber_id` | 75 |

32 first replies failed:

| Kind | Count |
|---|---|
| Reply is not valid JSON: wrapped in chatty prose | 12 |
| Reply is not valid JSON: the ticket was unreadable | 4 |
| Valid JSON that breaks the schema: urgency 7 | 6 |
| Valid JSON that breaks the schema: category outside the list | 10 |

In real use, these tickets would go to a support person with the text and the error. No automatic action is taken, and a rise in their number would signal a problem.

### 4. Policy answers (`support.py`)

**(a, b) Chunking and storage.** The five policy files are cut into 13 overlapping pieces and stored in Chroma with cosine distance. Chunks per file: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

**(c) Retrieval on the 16 evaluation questions.**

| Measure | Result |
|---|---|
| Answerable questions with the correct file in the top 3 | 12 of 12 |
| Answerable questions with the correct file at rank 1 | 12 of 12 |
| Top-1 similarity of the 12 answerable questions | 0.334 to 0.637 (mean 0.514) |
| Top-1 similarity of the 4 unanswerable questions | 0.069, -0.047, 0.295, 0.304 |
| Keyword baseline (most shared words, ties to the alphabetically first file), top-1 correct | 9 of 12 |

Questions use different words from the policies, so keyword matching got only 9 of 12 while embeddings got all 12. The roaming question (0.304) comes closest to passing, because it sounds like service and app wording.

**(d) Calibration and grounding.** The threshold is 0.319, halfway between the two groups. The gap is only 0.03, so a borderline question could flip with another setup, though none did here. Below the threshold it replies "I don't have enough information to answer that." without calling the model. Otherwise it answers using only the retrieved text. I ran all 16 questions with and without policy text, and saved the results in `outputs/rag_eval.csv`.

| Check | Result |
|---|---|
| Grounded answers that contain the expected fact | 12 of 12 |
| Unanswerable questions that get the fallback sentence | 4 of 4 |
| Ungrounded prompt | every one of the 16 questions gets the same confident invented answer ("As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.") |

**(e) Chunk size matters.** I also tried chunk size 200 with overlap 30:

| Setting | Chunks | Expected fact in the top-3 chunks | Grounded answers containing the fact |
|---|---|---|---|
| Size 400, overlap 60 | 13 | 12 of 12 | 12 of 12 |
| Size 200, overlap 30 | 25 | 11 of 12 | 8 of 12 |

Small chunks often cut a sentence in half. The needed fact then gets split or missed.

### 5. The Retention Copilot (`copilot.py`)

For each of the 15 subscribers it gathers the facts, finds the matching policy text and asks for a brief, which is then checked.

All 15 briefs were valid, 14 High and 1 Medium. Each uses `retention_offers_policy.txt` as its source. Per recommended action:

| Recommended action | Briefs |
|---|---|
| Offer an auto-renew setup call and a 7 day grace extension | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges | 4 |
| Offer a free add-on pack for 2 months | 6 |
| No retention offer applies; keep monitoring the account | 1 |

The offer rule from the policy:

| Subscriber | Offer | Briefs here |
|---|---|---|
| High risk with 3 or more failed recharges | auto-renew setup call and a 7 day grace extension | 4 |
| High risk (otherwise) with tenure of 12 months or more | loyalty discount of 15 percent on the next three recharges | 4 |
| High risk (otherwise) | free add-on pack for 2 months | 6 |
| Medium or Low risk | no offer | 1 |

TP01015 is just over the 0.40 line at 0.4021, so another setup could place it in Medium. The 15 briefs:

| Subscriber | Band | Probability | Tenure | Failed recharges | Action |
|---|---|---|---|---|---|
| TP00798 | High | 0.8176 | 13 | 3 | auto-renew setup call and grace extension |
| TP02346 | High | 0.7270 | 52 | 4 | auto-renew setup call and grace extension |
| TP02228 | High | 0.5828 | 22 | 1 | loyalty discount of 15 percent |
| TP00923 | High | 0.5319 | 46 | 1 | loyalty discount of 15 percent |
| TP00986 | High | 0.7046 | 0 | 0 | free add-on pack for 2 months |
| TP00453 | High | 0.5758 | 6 | 1 | free add-on pack for 2 months |
| TP00061 | High | 0.6887 | 0 | 0 | free add-on pack for 2 months |
| TP01620 | High | 0.6533 | 5 | 1 | free add-on pack for 2 months |
| TP00188 | High | 0.6572 | 38 | 3 | auto-renew setup call and grace extension |
| TP02317 | High | 0.4429 | 34 | 2 | loyalty discount of 15 percent |
| TP01548 | Medium | 0.3662 | 34 | 2 | no retention offer applies |
| TP01015 | High | 0.4021 | 16 | 2 | loyalty discount of 15 percent |
| TP00834 | High | 0.6513 | 10 | 2 | free add-on pack for 2 months |
| TP00447 | High | 0.4435 | 1 | 0 | free add-on pack for 2 months |
| TP02113 | High | 0.7454 | 50 | 3 | auto-renew setup call and grace extension |

## Limitations and Next Steps

Limitations:

1. The data is made up and covers only one time period.
2. A fixed mock model was used, so a real model would give different results.
3. The priority list uses test subscribers whose outcome is already known.
4. The search threshold has a very small margin.
5. The two churn models and the nearby thresholds cost almost the same, so the choice could change with another split.
6. Some results rest on very few cases.

Next steps: try a real model, add more months of data, set thresholds by segment, and test whether the offers actually work.
