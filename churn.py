from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import build_features

numeric = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
categorical = ["city", "plan_id", "payment_mode", "auto_renew"]
features = numeric + categorical
leaky = ["next_cycle_recharge_inr", "closure_request_logged"]


def make_preprocessor(num_columns, cat_columns):
    num_steps = Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_steps = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer(transformers=[("num", num_steps, num_columns), ("cat", cat_steps, cat_columns)])


def make_model(estimator):
    return Pipeline(steps=[("pre", make_preprocessor(numeric, categorical)), ("model", estimator)])


subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
data = build_features(subs, rech)
print("churned:", int(data["churned"].sum()), "of", len(data), "=", round(data["churned"].mean() * 100, 2), "%")
print("missing recency_days:", int(data["recency_days"].isna().sum()))

X_all = data[["subscriber_id"] + features + leaky]
y = data["churned"]
X_rest, X_test, y_rest, y_test = train_test_split(X_all, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
train = X_train[features]
val = X_val[features]
test = X_test[features]
print("train, validation, test rows:", len(train), len(val), len(test))
print("churners in each:", int(y_train.sum()), int(y_val.sum()), int(y_test.sum()))

clean_model = make_model(RandomForestClassifier(n_estimators=100, random_state=42))
clean_model.fit(train, y_train)
pred = clean_model.predict(val)
print("\nwithout leaky columns: accuracy", round(accuracy_score(y_val, pred), 3), "F1", round(f1_score(y_val, pred), 3))

leaky_pre = make_preprocessor(numeric + ["next_cycle_recharge_inr"], categorical + ["closure_request_logged"])
leaky_model = Pipeline(steps=[("pre", leaky_pre), ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
leaky_model.fit(X_train[features + leaky], y_train)
pred = leaky_model.predict(X_val[features + leaky])
print("with leaky columns: accuracy", round(accuracy_score(y_val, pred), 3), "F1", round(f1_score(y_val, pred), 3))

pre = make_preprocessor(numeric, categorical)
pre.fit(train)
prepared = pre.transform(train)
print("\ntransformed shape:", prepared.shape, "missing left:", int(np.isnan(prepared).sum()))

age_imputer = SimpleImputer(strategy="median")
age_imputer.fit(train[["age"]])
print("median age learned:", float(age_imputer.transform(pd.DataFrame({"age": [np.nan]}))[0][0]))
tenure_scaler = StandardScaler()
tenure_scaler.fit(train[["tenure_months"]])
print("mean tenure learned:", round(float(tenure_scaler.mean_[0]), 2),
      "full data mean:", round(float(data["tenure_months"].mean()), 2))

if y_train.mean() < 0.5:
    majority = 0
else:
    majority = 1
pred = []
for i in range(len(y_val)):
    pred.append(majority)
print("\nbaseline: accuracy", round(accuracy_score(y_val, pred), 3),
      "F1", round(f1_score(y_val, pred, zero_division=0), 3))

log_simple = make_model(LogisticRegression(max_iter=1000))
log_simple.fit(train, y_train)
pred = log_simple.predict(val)
print("logistic: accuracy", round(accuracy_score(y_val, pred), 3), "precision", round(precision_score(y_val, pred), 3),
      "recall", round(recall_score(y_val, pred), 3), "F1", round(f1_score(y_val, pred), 3))

tree = make_model(DecisionTreeClassifier(random_state=42))
tree.fit(train, y_train)
print("tree: train accuracy", round(tree.score(train, y_train), 3), "validation F1",
      round(f1_score(y_val, tree.predict(val)), 3))

forest = make_model(RandomForestClassifier(n_estimators=100, random_state=42))
forest.fit(train, y_train)
print("forest: train accuracy", round(forest.score(train, y_train), 3), "validation F1",
      round(f1_score(y_val, forest.predict(val)), 3))

print("\ndepth sweep")
for depth in range(1, 11):
    model = make_model(DecisionTreeClassifier(max_depth=depth, random_state=42))
    model.fit(train, y_train)
    print(f"  depth {depth:>2}: train accuracy {model.score(train, y_train):.3f}  "
          f"validation F1 {f1_score(y_val, model.predict(val)):.3f}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

c_values = [0.01, 0.1, 1, 10, 100]
log_grid = GridSearchCV(make_model(LogisticRegression(max_iter=1000)), {"model__C": c_values}, cv=cv, scoring="f1")
log_grid.fit(train, y_train)
n_log = len(log_grid.cv_results_["params"])
print("\nlogistic grid:", n_log, "combinations,", n_log * 5, "fits, best", log_grid.best_params_)
for c in c_values:
    scores = cross_val_score(make_model(LogisticRegression(max_iter=1000, C=c)), train, y_train, cv=cv, scoring="f1")
    print("  C", c, "mean F1", round(scores.mean(), 3))

log_model = make_model(LogisticRegression(max_iter=1000, C=log_grid.best_params_["model__C"]))
scores = cross_val_score(log_model, train, y_train, cv=cv, scoring="f1")
print("logistic CV F1", round(scores.mean(), 3), "std", round(scores.std(), 3))
log_model.fit(train, y_train)

rf_settings = {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
               "model__max_features": [3, 4, 5]}
rf_grid = GridSearchCV(make_model(RandomForestClassifier(random_state=42)), rf_settings, cv=cv, scoring="f1")
rf_grid.fit(train, y_train)
n_rf = len(rf_grid.cv_results_["params"])
print("\nforest grid:", n_rf, "combinations,", n_rf * 5, "fits, best", rf_grid.best_params_)

best = rf_grid.best_params_
rf_model = make_model(RandomForestClassifier(n_estimators=best["model__n_estimators"],
                                             max_depth=best["model__max_depth"],
                                             max_features=best["model__max_features"], random_state=42))
scores = cross_val_score(rf_model, train, y_train, cv=cv, scoring="f1")
print("forest CV F1", round(scores.mean(), 3), "std", round(scores.std(), 3))
rf_model.fit(train, y_train)

thresholds = []
for step in range(2, 19):
    thresholds.append(step / 20)


def cost_curve(proba):
    costs = []
    for threshold in thresholds:
        matrix = confusion_matrix(y_val, (proba >= threshold).astype(int))
        tn, fp, fn, tp = matrix.ravel()
        costs.append(1200 * int(fn) + 300 * int(fp))
    return costs


def cheapest(costs):
    threshold = thresholds[0]
    cost = costs[0]
    for i in range(len(thresholds)):
        if costs[i] < cost:
            cost = costs[i]
            threshold = thresholds[i]
    return threshold, cost


log_costs = cost_curve(log_model.predict_proba(val)[:, 1])
rf_costs = cost_curve(rf_model.predict_proba(val)[:, 1])
print("\nthreshold  logistic cost  forest cost")
for i in range(len(thresholds)):
    print(f"{thresholds[i]:>9.2f}  {log_costs[i]:>13}  {rf_costs[i]:>11}")
log_threshold, log_cost = cheapest(log_costs)
rf_threshold, rf_cost = cheapest(rf_costs)
print("logistic threshold", log_threshold, "validation cost", log_cost)
print("forest threshold", rf_threshold, "validation cost", rf_cost)

if rf_cost < log_cost:
    chosen_name = "random forest"
    chosen_model = rf_model
else:
    chosen_name = "logistic regression"
    chosen_model = log_model
print("chosen model:", chosen_name)

churners = int(y_test.sum())
print("\ntest set, no action cost:", 1200 * churners, "offer everybody cost:", 300 * (len(y_test) - churners))


def test_report(name, model, threshold):
    pred = (model.predict_proba(test)[:, 1] >= threshold).astype(int)
    matrix = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = matrix.ravel()
    print(name, "TN", tn, "FP", fp, "FN", fn, "TP", tp)
    print("  precision", round(precision_score(y_test, pred), 3), "recall", round(recall_score(y_test, pred), 3),
          "F1", round(f1_score(y_test, pred), 3), "cost", 1200 * int(fn) + 300 * int(fp))


test_report("logistic regression", log_model, log_threshold)
test_report("random forest", rf_model, rf_threshold)

importance = pd.DataFrame({"feature": rf_model.named_steps["pre"].get_feature_names_out(),
                           "importance": rf_model.named_steps["model"].feature_importances_})
print("\ntop five forest features")
print(importance.sort_values("importance", ascending=False).head(5).to_string(index=False))

coefficients = pd.DataFrame({"feature": log_model.named_steps["pre"].get_feature_names_out(),
                             "coefficient": log_model.named_steps["model"].coef_[0]})
wanted = ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days"]
print("\nlogistic coefficients")
print(coefficients[coefficients["feature"].isin(wanted)].to_string(index=False))

outputs = Path("outputs")
outputs.mkdir(exist_ok=True)
joblib.dump(chosen_model, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
test_proba = chosen_model.predict_proba(test)[:, 1]
print("\nreloaded model gives the same test probabilities:",
      np.array_equal(test_proba, reloaded.predict_proba(test)[:, 1]))

scores_table = pd.DataFrame({"subscriber_id": X_test["subscriber_id"].tolist(),
                             "churn_probability": test_proba.tolist(), "churned": y_test.tolist()})
scores_table.to_csv("outputs/test_scores.csv", index=False)
print("test_scores.csv rows:", len(scores_table))
