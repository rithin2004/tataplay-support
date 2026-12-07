import json
import re
import sqlite3
from pathlib import Path
from typing import Literal

import chromadb
import joblib
import numpy as np
import pandas as pd
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import llm_client
import mock_llm
from features import build_features

feature_columns = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
                   "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
                   "n_success_6m", "n_failed_6m", "recency_days", "city", "plan_id", "payment_mode", "auto_renew"]
policy_files = ["cancellation_policy.txt", "plan_change_policy.txt", "recharge_and_refund_policy.txt",
                "retention_offers_policy.txt", "technical_support_policy.txt"]


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def chunk_text(text, size=400, overlap=60):
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start = start + size - overlap
    return chunks


def retrieve(query, k=3):
    found = collection.query(query_texts=[query], n_results=k)
    items = []
    for i in range(len(found["documents"][0])):
        items.append({"source": found["metadatas"][0][i]["source"],
                      "similarity": 1 - found["distances"][0][i],
                      "text": found["documents"][0][i]})
    return items


def band_for(probability):
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def needed_phrase(band, tenure, failed):
    if band == "High" and failed >= 3:
        return "auto-renew setup call"
    if band == "High" and tenure >= 12:
        return "15 percent"
    if band == "High":
        return "free add-on pack"
    return "No retention offer applies"


def get_subscriber(subscriber_id):
    digits = len(re.findall(r"\d", subscriber_id))
    if not subscriber_id.startswith("TP") or len(subscriber_id) != 7 or digits != 5:
        raise ValueError("unexpected subscriber id: " + subscriber_id)
    where = " WHERE subscriber_id = '" + subscriber_id + "'"
    subscriber = pd.read_sql_query("SELECT * FROM subscribers" + where, conn)
    recharges = pd.read_sql_query("SELECT * FROM recharges" + where, conn)
    tenure = pd.read_sql_query("SELECT tenure_months FROM subscribers" + where, conn)
    failed = pd.read_sql_query("SELECT COUNT(*) AS n FROM recharges" + where + " AND status = 'failed'", conn)
    return subscriber, recharges, int(tenure["tenure_months"].iloc[0]), int(failed["n"].iloc[0])


def rescore(subscriber, recharges):
    row = build_features(subscriber, recharges)[feature_columns].replace({None: np.nan})
    return model.predict_proba(row)[:, 1][0]


def get_context(band, tenure, failed):
    query = ("retention offer for a " + band + " risk subscriber with " + str(tenure)
             + " months tenure and " + str(failed) + " failed recharges")
    blocks = []
    for item in retrieve(query, 3):
        blocks.append("[" + item["source"] + "]\n" + item["text"])
    return "\n\n".join(blocks)


def ask_brief(facts_text, context):
    system = ("RETENTION BRIEF. Give back only one JSON object with subscriber_id, risk_band, "
              "recommended_action and policy_source. Use only the policy text below.")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": facts_text + "\n\nPOLICY CONTEXT:\n" + context}]
    attempts = 1
    brief = None
    reply = llm_client.call_llm(messages)
    while brief is None:
        try:
            brief = parser.invoke(reply)
        except OutputParserException as error:
            if attempts > 2:
                raise ValueError("no valid brief after two retries")
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": "VALIDATION ERROR: " + str(error)})
            reply = llm_client.call_llm(messages)
            attempts += 1
    return brief, attempts


def check_brief(brief, subscriber_id, band, tenure, failed):
    if brief.subscriber_id != subscriber_id:
        raise ValueError("wrong subscriber in the brief for " + subscriber_id)
    if brief.risk_band != band:
        raise ValueError("wrong risk band in the brief for " + subscriber_id)
    if brief.policy_source not in policy_files:
        raise ValueError("unknown policy file in the brief for " + subscriber_id)
    if needed_phrase(band, tenure, failed) not in brief.recommended_action:
        raise ValueError("action does not follow the policy rule for " + subscriber_id)


def build_brief(subscriber_id):
    subscriber, recharges, tenure, failed = get_subscriber(subscriber_id)
    probability = probabilities[subscriber_id]
    if np.round(rescore(subscriber, recharges), 4) != np.round(probability, 4):
        raise ValueError("re-scored probability differs from the file for " + subscriber_id)

    band = band_for(probability)
    segment = segment_names[subscriber_id]
    facts_text = ("FACTS:\nsubscriber_id: " + subscriber_id + "\nrisk_band: " + band
                  + "\ntenure_months: " + str(tenure) + "\nfailed_recharges_6m: " + str(failed)
                  + "\nsegment: " + segment)
    brief, attempts = ask_brief(facts_text, get_context(band, tenure, failed))
    check_brief(brief, subscriber_id, band, tenure, failed)

    facts = {"subscriber_id": subscriber_id, "risk_band": band, "churn_probability": round(float(probability), 4),
             "tenure_months": tenure, "failed_recharges_6m": failed, "segment": segment}
    return {"facts": facts, "brief": json.loads(brief.model_dump_json()), "attempts": attempts}


conn = sqlite3.connect("data/tataplay.db")
model = joblib.load("outputs/churn_model.joblib")
priority = pd.read_csv("outputs/retention_priority.csv")
segments = pd.read_csv("outputs/segments.csv")
probabilities = dict(zip(priority["subscriber_id"].tolist(), priority["churn_probability"].tolist()))
segment_names = dict(zip(segments["subscriber_id"].tolist(), segments["segment_name"].tolist()))

embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
client = chromadb.Client()
collection = client.create_collection(name="policies", embedding_function=embedder, metadata={"hnsw:space": "cosine"})
documents = []
ids = []
metadatas = []
for name in policy_files:
    with open("data/policies/" + name) as f:
        chunks = chunk_text(f.read(), 400, 60)
    for i in range(len(chunks)):
        documents.append(chunks[i])
        ids.append(name + "_" + str(i))
        metadatas.append({"source": name, "chunk": i})
collection.add(documents=documents, ids=ids, metadatas=metadatas)
parser = PydanticOutputParser(pydantic_object=RetentionBrief)

mock_llm.reset()
llm_client.reset_stats()
briefs = []
for subscriber_id in priority["subscriber_id"].tolist():
    briefs.append(build_brief(subscriber_id))

Path("outputs").mkdir(exist_ok=True)
lines = []
band_counts = {}
action_counts = {}
for item in briefs:
    lines.append(json.dumps(item))
    band = item["brief"]["risk_band"]
    action = item["brief"]["recommended_action"]
    if band in band_counts:
        band_counts[band] += 1
    else:
        band_counts[band] = 1
    if action in action_counts:
        action_counts[action] += 1
    else:
        action_counts[action] = 1
with open("outputs/retention_briefs.jsonl", "w") as f:
    f.write("\n".join(lines) + "\n")

print("valid briefs:", len(briefs), "of", len(priority))
print("per risk band:", band_counts)
for action in action_counts:
    print(action_counts[action], "x", action)
for item in briefs:
    facts = item["facts"]
    print(facts["subscriber_id"], facts["risk_band"], facts["churn_probability"], "tenure", facts["tenure_months"],
          "failed", facts["failed_recharges_6m"], "|", item["brief"]["policy_source"], "|",
          item["brief"]["recommended_action"])
