import sqlite3
import pandas as pd

pd.set_option("display.width", 120)

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

conn = sqlite3.connect("data/tataplay.db")
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

print("subscribers:", pd.read_sql_query("SELECT COUNT(*) FROM subscribers", conn).iloc[0, 0])
print("recharges:", pd.read_sql_query("SELECT COUNT(*) FROM recharges", conn).iloc[0, 0])
print("plans:", pd.read_sql_query("SELECT COUNT(*) FROM plans", conn).iloc[0, 0])

f = open("sql/queries.sql")
text = f.read()
f.close()
queries = text.split(";")
queries = [q.strip() for q in queries if q.strip() != ""]

q1 = pd.read_sql_query(queries[0], conn)
print("\nQ1 revenue by plan")
print(q1)

df = recharges[recharges["status"] == "success"]
df = df.merge(subscribers[["subscriber_id", "plan_id"]], on="subscriber_id")
df = df.merge(plans[["plan_id", "plan_name"]], on="plan_id")
premium = df[df["plan_name"] == "Premium"]
print("\npandas check for Premium")
print("sum:", premium["amount_inr"].sum())
print("mean:", round(premium["amount_inr"].mean(), 2))
print("subscribers:", premium["subscriber_id"].nunique())

q2 = pd.read_sql_query(queries[1], conn)
print("\nQ2 never successfully recharged:", len(q2))
print("with tenure_months = 0:", (q2["tenure_months"] == 0).sum())
print(q2.head(10))

q3 = pd.read_sql_query(queries[2], conn)
print("\nQ3 subscribers with RANK() = 1 per city")
print(q3[q3["rnk"] == 1]["city"].value_counts().sort_index())
print("\nROW_NUMBER() = 1 per city")
print(q3[q3["row_num"] == 1]["city"].value_counts().sort_index())
print("\nKolkata first four rows")
print(q3[q3["city"] == "Kolkata"].head(4))

q4 = pd.read_sql_query(queries[3], conn)
print("\nQ4 running total for TP00010")
print(q4)

conn.close()
