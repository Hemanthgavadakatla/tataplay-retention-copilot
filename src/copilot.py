import os
import json
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

from features import numeric_cols, categorical_cols, build_features
from llm_client import call_llm, reset_stats, stats
import rag
import mock_llm

POLICY_FILES = sorted(os.listdir("data/policies"))

SYSTEM = ("RETENTION BRIEF. You write a short retention brief for one subscriber for the retention desk. "
          "Reply with one JSON object only, with the keys subscriber_id, risk_band, recommended_action and policy_source. "
          "Use only the policy context below to choose the action, and give the file name of the policy you used "
          "as policy_source.")


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)

conn = sqlite3.connect("data/tataplay.db")
model = joblib.load("outputs/churn_model.joblib")
priority = pd.read_csv("outputs/retention_priority.csv")
segments = pd.read_csv("outputs/segments.csv")


def get_risk_band(probability):
    """High from 0.40, Medium from 0.20, otherwise Low."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def check_brief(reply, subscriber_id, risk_band):
    """Parse the reply with Pydantic and check it matches the facts we sent."""
    brief = parser.parse(reply)
    if brief.subscriber_id != subscriber_id:
        raise OutputParserException("subscriber_id should be " + subscriber_id)
    if brief.risk_band != risk_band:
        raise OutputParserException("risk_band should be " + risk_band)
    if brief.policy_source not in POLICY_FILES:
        raise OutputParserException("policy_source must be one of " + ", ".join(POLICY_FILES))
    return brief


def build_brief(subscriber_id):
    """Collect the facts for one subscriber, ask the model for a brief and validate it."""
    tenure = pd.read_sql_query(
        "SELECT tenure_months FROM subscribers WHERE subscriber_id = ?", conn, params=[subscriber_id]
    ).iloc[0, 0]
    n_failed = pd.read_sql_query(
        "SELECT COUNT(*) FROM recharges WHERE subscriber_id = ? AND status = 'failed' "
        "AND recharge_date <= '2026-03-31'", conn, params=[subscriber_id]
    ).iloc[0, 0]
    tenure = int(tenure)
    n_failed = int(n_failed)

    sub = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=[subscriber_id])
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=[subscriber_id])
    row = build_features(sub, rech).replace({None: np.nan})
    rescored = model.predict_proba(row[numeric_cols + categorical_cols])[0, 1]

    probability = priority[priority["subscriber_id"] == subscriber_id]["churn_probability"].iloc[0]
    assert round(rescored, 4) == round(probability, 4), "re-scored probability does not match the file"

    risk_band = get_risk_band(probability)
    segment = segments[segments["subscriber_id"] == subscriber_id]["segment_name"].iloc[0]

    query = ("retention offer for a " + risk_band + " risk subscriber with " + str(tenure)
             + " months tenure and " + str(n_failed) + " failed recharges")
    chunks = rag.retrieve(query, 3)

    user = ("FACTS:\n"
            + "subscriber_id: " + subscriber_id + "\n"
            + "risk_band: " + risk_band + "\n"
            + "tenure_months: " + str(tenure) + "\n"
            + "failed_recharges_6m: " + str(n_failed) + "\n"
            + "segment: " + segment + "\n"
            + "\nPOLICY CONTEXT:\n" + rag.build_context(chunks))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    brief = None
    attempts = 0
    while attempts < 3:
        attempts += 1
        reply = call_llm(messages)
        try:
            brief = check_brief(reply, subscriber_id, risk_band)
            break
        except OutputParserException as e:
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": "VALIDATION ERROR: " + str(e)})

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(float(probability), 4),
        "rescored_probability": round(float(rescored), 4),
        "risk_band": risk_band,
        "tenure_months": tenure,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "retrieved_sources": [c["source"] for c in chunks],
    }
    return {
        "facts": facts,
        "status": "valid" if brief else "manual_review",
        "attempts": attempts,
        "brief": json.loads(brief.model_dump_json()) if brief else None,
    }


if __name__ == "__main__":
    mock_llm.reset()
    reset_stats()

    results = []
    for sid in priority["subscriber_id"]:
        results.append(build_brief(sid))

    f = open("outputs/retention_briefs.jsonl", "w")
    for r in results:
        f.write(json.dumps(r) + "\n")
    f.close()

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 80)
    rows = []
    for r in results:
        rows.append({
            "subscriber_id": r["facts"]["subscriber_id"],
            "prob": r["facts"]["churn_probability"],
            "band": r["facts"]["risk_band"],
            "tenure": r["facts"]["tenure_months"],
            "failed": r["facts"]["failed_recharges_6m"],
            "segment": r["facts"]["segment"],
            "action": r["brief"]["recommended_action"] if r["brief"] else None,
            "source": r["brief"]["policy_source"] if r["brief"] else None,
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    print("\nvalid briefs:", sum(1 for r in results if r["status"] == "valid"), "of", len(results))
    print("\nper risk band:")
    print(table["band"].value_counts())
    print("\nper action:")
    print(table["action"].value_counts())
    print("\nsources:", list(table["source"].unique()))
    print("rate limits recovered:", stats["rate_limited"])
    print("\nsaved outputs/retention_briefs.jsonl")
