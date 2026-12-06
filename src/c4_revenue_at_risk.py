import joblib
import pandas as pd

pd.set_option("display.width", 200)

scores = pd.read_csv("outputs/test_scores.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv")
segments = pd.read_csv("outputs/segments.csv")
ridge = joblib.load("outputs/spend_ridge.joblib")

features = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
            "sports_hours_per_week", "channels_watched", "support_calls_90d"]

df = scores.merge(subscribers, on="subscriber_id", how="left", suffixes=("", "_sub"))
df = df.merge(segments, on="subscriber_id", how="left")
print("test subscribers:", len(df))

df["predicted_next_recharge_inr"] = ridge.predict(df[features]).round(2)
df["revenue_at_risk_inr"] = (df["churn_probability"] * df["predicted_next_recharge_inr"]).round(2)

top = df.sort_values("revenue_at_risk_inr", ascending=False).head(15)
top = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
           "revenue_at_risk_inr", "segment_name", "churned"]]
top.to_csv("outputs/retention_priority.csv", index=False)
print(top.round(3))

print("\ntop 15 revenue at risk:", round(top["revenue_at_risk_inr"].sum(), 2))
print("churned in top 15:", top["churned"].sum())
print("all 480 revenue at risk:", round(df["revenue_at_risk_inr"].sum(), 2))
print("\nsaved outputs/retention_priority.csv")
