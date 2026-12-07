import pandas as pd


def build_features(subs, rech):
    snapshot = pd.to_datetime("2026-03-31")
    rech = rech.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

    rech = rech[rech["recharge_date"] <= snapshot]

    success = rech[rech["status"] == "success"]
    failed = rech[rech["status"] == "failed"]

    success_summary = success.groupby("subscriber_id").agg(
        n_success_6m=("recharge_id", "count"), last_success=("recharge_date", "max")).reset_index()

    failed_summary = failed.groupby("subscriber_id").agg(n_failed_6m=("recharge_id", "count")).reset_index()

    data = subs.merge(success_summary, on="subscriber_id", how="left")
    data = data.merge(failed_summary, on="subscriber_id", how="left")

    data["n_success_6m"] = data["n_success_6m"].fillna(0).astype(int)
    data["n_failed_6m"] = data["n_failed_6m"].fillna(0).astype(int)

    data["recency_days"] = (snapshot - data["last_success"]).dt.days
    data = data.drop(columns=["last_success"])
    return data
