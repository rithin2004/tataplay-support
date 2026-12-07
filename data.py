import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def show_columns(df):
    missing = df.isna().sum()
    table = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": missing,
                          "missing_pct": (missing / len(df) * 100).round(2)})
    print(table.to_string())


subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

print("subscribers shape:", subs.shape)
show_columns(subs)
print("\nrecharges shape:", rech.shape)
show_columns(rech)

print("\nsubscriber duplicate rows:", int(subs.duplicated().sum()))
print("distinct subscriber_id:", subs["subscriber_id"].nunique())
print("blank age:", int(subs["age"].isna().sum()))
print("age outside 10 to 100:", int(((subs["age"] < 10) | (subs["age"] > 100)).sum()))
print("blank payment_mode:", int(subs["payment_mode"].isna().sum()))
print("raw city spellings:", subs["city"].nunique())
print("raw auto_renew spellings:", subs["auto_renew"].nunique())
print("blank next_cycle_recharge_inr:", int(subs["next_cycle_recharge_inr"].isna().sum()))
print("recharge duplicate rows:", int(rech.duplicated().sum()))
print("distinct recharge_id:", rech["recharge_id"].nunique())
text_amounts = 0
for value in rech["amount_inr"].tolist():
    if "INR" in value:
        text_amounts += 1
print("amounts that are not plain numbers:", text_amounts)
print("raw status spellings:", rech["status"].nunique())
print("recharges with unknown subscriber:", int((~rech["subscriber_id"].isin(subs["subscriber_id"])).sum()))

rows_before = len(subs)
subs = subs.drop_duplicates()
print("\nduplicate subscribers removed:", rows_before - len(subs))

city_map = {"chennai": "Chennai", "madras": "Chennai", "mumbai": "Mumbai", "bombay": "Mumbai",
            "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "delhi": "Delhi", "new delhi": "Delhi",
            "hyderabad": "Hyderabad", "hyd": "Hyderabad", "pune": "Pune", "kolkata": "Kolkata",
            "calcutta": "Kolkata"}
old_values = subs["city"].tolist()
new_values = []
changed = 0
for value in old_values:
    new_value = city_map[value.strip().lower()]
    new_values.append(new_value)
    if new_value != value:
        changed += 1
subs["city"] = new_values
print("city values changed:", changed)

auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
old_values = subs["auto_renew"].tolist()
new_values = []
changed = 0
for value in old_values:
    new_value = auto_map[value.strip().lower()]
    new_values.append(new_value)
    if new_value != value:
        changed += 1
subs["auto_renew"] = new_values
print("auto_renew values changed:", changed)

bad_age = (subs["age"] < 10) | (subs["age"] > 100)
subs["age"] = np.where(bad_age, np.nan, subs["age"])
print("ages set to missing:", int(bad_age.sum()))

rows_before = len(rech)
rech = rech.drop_duplicates()
print("duplicate recharges removed:", rows_before - len(rech))

known = rech["subscriber_id"].isin(subs["subscriber_id"])
print("recharges with unknown subscriber removed:", int((~known).sum()))
rech = rech[known].copy()

old_values = rech["status"].tolist()
new_values = []
changed = 0
for value in old_values:
    new_value = value.strip().lower()
    new_values.append(new_value)
    if new_value != value:
        changed += 1
rech["status"] = new_values
print("status values changed:", changed)

monthly = dict(zip(subs["subscriber_id"], subs["monthly_recharge_inr"]))
amounts = []
rebuilt = 0
for subscriber_id, value in zip(rech["subscriber_id"].tolist(), rech["amount_inr"].tolist()):
    if "INR" in value:
        amounts.append(monthly[subscriber_id])
        rebuilt += 1
    else:
        number = float(value)
        amounts.append(int(number))
rech["amount_inr"] = amounts
print("amounts rebuilt:", rebuilt)

rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])

print("\nclean subscribers:", len(subs))
print("city counts:", subs["city"].value_counts().to_dict())
print("auto_renew counts:", subs["auto_renew"].value_counts().to_dict())
print("missing age:", int(subs["age"].isna().sum()))
print("missing payment_mode:", int(subs["payment_mode"].isna().sum()))
print("churned:", int(subs["churned"].sum()), "rate:", round(subs["churned"].mean() * 100, 2), "%")
print("clean recharges:", len(rech))
print("status counts:", rech["status"].value_counts().to_dict())
print("successful amount INR:", int(rech[rech["status"] == "success"]["amount_inr"].sum()))

Path("data/clean").mkdir(exist_ok=True)
subs.to_csv("data/clean/subscribers.csv", index=False)
rech.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)

with open("data/tataplay.db", "w") as f:
    pass
conn = sqlite3.connect("data/tataplay.db")
conn.executescript("""
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY, plan_name TEXT, monthly_price_inr, hd_included, channel_count
);
CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY, city TEXT, plan_id TEXT, tenure_months, age REAL, payment_mode TEXT,
    auto_renew TEXT, add_on_count, monthly_recharge_inr, hours_watched_per_week REAL,
    hd_hours_per_week REAL, sports_hours_per_week REAL, channels_watched, support_calls_90d,
    closure_request_logged TEXT, next_cycle_recharge_inr REAL, churned
);
CREATE TABLE recharges (
    recharge_id TEXT PRIMARY KEY, subscriber_id TEXT, recharge_date TEXT, amount_inr, status TEXT, channel TEXT
);
""")

text_columns = {
    "plans": ["plan_id", "plan_name"],
    "subscribers": ["subscriber_id", "city", "plan_id", "payment_mode", "auto_renew", "closure_request_logged"],
    "recharges": ["recharge_id", "subscriber_id", "recharge_date", "status", "channel"],
}

for table in ["plans", "subscribers", "recharges"]:
    df = pd.read_csv(f"data/clean/{table}.csv")
    names = df.columns.tolist()

    columns = []
    for name in names:
        values = df[name].tolist()
        blanks = df[name].isna().tolist()
        cells = []
        for i in range(len(values)):
            blank = blanks[i]
            if blank:
                cells.append("NULL")
            elif name in text_columns[table]:
                cells.append("'" + values[i].replace("'", "''") + "'")
            else:
                cells.append(str(values[i]))
        columns.append(cells)

    statements = []
    for i in range(len(df)):
        row = []
        for j in range(len(names)):
            row.append(columns[j][i])
        statements.append(f"INSERT INTO {table} VALUES (" + ", ".join(row) + ");")

    conn.executescript("\n".join(statements))
    count = pd.read_sql_query(f"SELECT COUNT(*) AS n FROM {table}", conn)["n"].iloc[0]
    print("table", table, "rows:", count)

with open("sql/queries.sql") as f:
    queries = f.read().split("\n\n")

q1 = pd.read_sql_query(queries[0].strip(), conn)
q2 = pd.read_sql_query(queries[1].strip(), conn)
q3 = pd.read_sql_query(queries[2].strip(), conn)
q4 = pd.read_sql_query(queries[3].strip(), conn)

print("\nQ1 revenue by plan")
print(q1.to_string(index=False))

success = rech[rech["status"] == "success"]
joined = success.merge(subs, on="subscriber_id").merge(plans, on="plan_id")
by_plan = joined.groupby("plan_name").agg(revenue=("amount_inr", "sum"), average=("amount_inr", "mean"),
                                          subscribers=("subscriber_id", "nunique"))
print("\nsame figures with pandas groupby")
print(by_plan.round(2).to_string())

print("\nQ2 never recharged:", len(q2), "with tenure 0:", int((q2["tenure_months"] == 0).sum()))

print("\nQ3 rank 1 per city:", q3[q3["rank_no"] == 1].groupby("city")["subscriber_id"].count().to_dict())
print("Q3 row number 1 per city:", q3[q3["row_no"] == 1].groupby("city")["subscriber_id"].count().to_dict())
print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

print("\nQ4 running total for TP00010")
print(q4.to_string(index=False))
