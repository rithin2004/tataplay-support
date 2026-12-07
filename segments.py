from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

subs = pd.read_csv("data/clean/subscribers.csv")
cluster_columns = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(subs[cluster_columns])

inertias = []
print(" K   inertia  silhouette")
for k in range(2, 9):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(X_scaled)
    inertias.append(model.inertia_)
    print(f"{k:>2}  {model.inertia_:>8.1f}  {silhouette_score(X_scaled, labels):>8.3f}")
for i in range(1, len(inertias)):
    print("inertia fall from K", i + 1, "to", i + 2, ":", round(inertias[i - 1] - inertias[i], 1))

kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
labels = kmeans.fit_predict(X_scaled)
subs["segment_id"] = labels

profile = subs.groupby("segment_id").agg(size=("subscriber_id", "count"),
                                         mean_tenure=("tenure_months", "mean"),
                                         mean_hours=("hours_watched_per_week", "mean"),
                                         mean_recharge=("monthly_recharge_inr", "mean"),
                                         churn_rate=("churned", "mean")).reset_index()
print("\nsegment profile")
print(profile.round(3).to_string(index=False))

ids = profile["segment_id"].tolist()
recharges = profile["mean_recharge"].tolist()
churn_rates = profile["churn_rate"].tolist()
premium_id = ids[0]
top_recharge = recharges[0]
at_risk_id = ids[0]
top_churn = churn_rates[0]
for i in range(len(ids)):
    if recharges[i] > top_recharge:
        top_recharge = recharges[i]
        premium_id = ids[i]
    if churn_rates[i] > top_churn:
        top_churn = churn_rates[i]
        at_risk_id = ids[i]

others = []
for i in range(len(ids)):
    if ids[i] != premium_id and ids[i] != at_risk_id:
        others.append(ids[i])
recharge_by_id = dict(zip(ids, recharges))
if recharge_by_id[others[0]] > recharge_by_id[others[1]]:
    mid_id = others[0]
    budget_id = others[1]
else:
    mid_id = others[1]
    budget_id = others[0]

names = {premium_id: "Premium", at_risk_id: "At-Risk",
         mid_id: "Regular", budget_id: "Budget"}
actions = {premium_id: "Give loyalty perks and priority support.",
           at_risk_id: "Call early and set up auto-renew with an offer.",
           mid_id: "Suggest HD and sports packs.",
           budget_id: "Keep prices low and suggest content they like."}
for segment_id in ids:
    print("segment", segment_id, ":", names[segment_id], ":", actions[segment_id])

new_row = pd.DataFrame({"tenure_months": [4], "hours_watched_per_week": [15], "monthly_recharge_inr": [520]})
new_scaled = scaler.transform(new_row)
print("\nnew subscriber scaled:", np.round(new_scaled[0], 3).tolist())

scaled = pd.DataFrame(X_scaled, columns=cluster_columns)
scaled["segment_id"] = labels
centroids = scaled.groupby("segment_id")[cluster_columns].mean()
print(centroids.round(3).to_string())

distances = {}
for segment_id in ids:
    centre = centroids.loc[segment_id].tolist()
    total = 0
    for j in range(3):
        difference = new_scaled[0][j] - centre[j]
        total = total + difference ** 2
    distances[segment_id] = np.sqrt(total)
    print("distance to", names[segment_id], ":", round(distances[segment_id], 3))

nearest = ids[0]
for segment_id in ids:
    if distances[segment_id] < distances[nearest]:
        nearest = segment_id
print("nearest by hand:", names[nearest])
print("kmeans.predict:", names[int(kmeans.predict(new_scaled)[0])])

subs["segment_name"] = subs["segment_id"].map(names)
outputs = Path("outputs")
outputs.mkdir(exist_ok=True)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("segments.csv rows:", len(subs))

viewing = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
correlation = subs[viewing].corr()
print("\ncorrelation")
print(correlation.round(3).to_string())
print("pairs above 0.9")
for i in range(len(viewing)):
    for j in range(len(viewing)):
        if j > i:
            value = correlation.iloc[i, j]
            if np.abs(value) > 0.9:
                print("  ", viewing[i], viewing[j], round(float(value), 3))

spend = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stayed = subs[subs["churned"] == 0]
X_train, X_test, y_train, y_test = train_test_split(stayed[spend], stayed["next_cycle_recharge_inr"],
                                                    test_size=0.2, random_state=42)
print("\nspend train and test rows:", len(X_train), len(X_test))
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def make_pipe(estimator):
    return Pipeline(steps=[("scale", StandardScaler()), ("model", estimator)])


def test_scores_for(name, pipe, cv_r2):
    pred = pipe.predict(X_test)
    print(name, "CV R2", round(cv_r2, 4), "test R2", round(r2_score(y_test, pred), 4),
          "MAE", round(mean_absolute_error(y_test, pred), 2),
          "RMSE", round(np.sqrt(mean_squared_error(y_test, pred)), 2))


linear = make_pipe(LinearRegression())
linear_cv = cross_val_score(linear, X_train, y_train, cv=5, scoring="r2").mean()
linear.fit(X_train, y_train)
test_scores_for("linear", linear, linear_cv)

ridge_grid = GridSearchCV(make_pipe(Ridge()), {"model__alpha": alphas}, cv=5, scoring="r2")
ridge_grid.fit(X_train, y_train)
ridge_alpha = ridge_grid.best_params_["model__alpha"]
ridge = make_pipe(Ridge(alpha=ridge_alpha))
ridge.fit(X_train, y_train)
print("ridge best alpha", ridge_alpha)
test_scores_for("ridge", ridge, ridge_grid.best_score_)

lasso_grid = GridSearchCV(make_pipe(Lasso(max_iter=10000)), {"model__alpha": alphas}, cv=5, scoring="r2")
lasso_grid.fit(X_train, y_train)
lasso_alpha = lasso_grid.best_params_["model__alpha"]
lasso = make_pipe(Lasso(alpha=lasso_alpha, max_iter=10000))
lasso.fit(X_train, y_train)
print("lasso best alpha", lasso_alpha)
test_scores_for("lasso", lasso, lasso_grid.best_score_)

coef = lasso.named_steps["model"].coef_
print("\nlasso coefficients")
for i in range(len(spend)):
    print(f"  {spend[i]:<26} {coef[i]:>9.4f}")

table = X_train.copy()
table["target"] = y_train
hours = 0
for i in range(len(spend)):
    if spend[i] == "hours_watched_per_week":
        hours = i
linear_coefs = []
ridge_coefs = []
print("\nhours coefficient on five subsamples")
for k in range(5):
    sample = table.sample(frac=0.8, random_state=k)
    model = make_pipe(LinearRegression())
    model.fit(sample[spend], sample["target"])
    linear_coefs.append(model.named_steps["model"].coef_[hours])
    model = make_pipe(Ridge(alpha=30))
    model.fit(sample[spend], sample["target"])
    ridge_coefs.append(model.named_steps["model"].coef_[hours])
    print(f"  k={k}: linear {linear_coefs[-1]:.3f}  ridge {ridge_coefs[-1]:.3f}")
print("standard deviation: linear", round(np.array(linear_coefs).std(), 3),
      "ridge", round(np.array(ridge_coefs).std(), 3))

scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")
feature_table = subs[spend].copy()
feature_table["subscriber_id"] = subs["subscriber_id"]
risk = scores.merge(feature_table, on="subscriber_id", how="left")
risk = risk.merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
risk["predicted_next_recharge_inr"] = ridge.predict(risk[spend])
risk["revenue_at_risk_inr"] = risk["churn_probability"] * risk["predicted_next_recharge_inr"]
top = risk.sort_values("revenue_at_risk_inr", ascending=False).head(15)
priority = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
                "segment_name", "churned"]]
priority.to_csv("outputs/retention_priority.csv", index=False)
print("\npriority list")
print(priority.round(3).to_string(index=False))
print("revenue at risk total:", round(priority["revenue_at_risk_inr"].sum(), 2))
print("churned among the 15:", int(priority["churned"].sum()))
