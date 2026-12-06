import os
import pandas as pd

recharges = pd.read_csv("data/raw/recharges.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv")
plans = pd.read_csv("data/raw/plans.csv")

print("rows before:", len(recharges))

recharges = recharges.drop_duplicates()
print("rows after removing duplicates:", len(recharges))

unknown = ~recharges["subscriber_id"].isin(subscribers["subscriber_id"])
print("rows with unknown subscriber:", unknown.sum())
recharges = recharges[~unknown]
print("rows now:", len(recharges))

old_status = recharges["status"].copy()
recharges["status"] = recharges["status"].str.lower()
print("\nstatus values changed:", (old_status != recharges["status"]).sum())
print(recharges["status"].value_counts())

recharges = recharges.merge(subscribers[["subscriber_id", "monthly_recharge_inr"]], on="subscriber_id", how="left")
recharges["amount"] = pd.to_numeric(recharges["amount_inr"], errors="coerce")
text_amount = recharges["amount"].isnull()
print("\namounts that were text:", text_amount.sum())
print(recharges[text_amount]["amount_inr"].head())

recharges.loc[text_amount, "amount"] = recharges.loc[text_amount, "monthly_recharge_inr"]
recharges["amount_inr"] = recharges["amount"].astype(int)
recharges = recharges.drop(columns=["amount", "monthly_recharge_inr"])
print("amounts rebuilt:", text_amount.sum())

recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], format="%Y-%m-%d")
print("first date:", recharges["recharge_date"].min())
print("last date:", recharges["recharge_date"].max())

success = recharges[recharges["status"] == "success"]
print("\ntotal successful recharge amount:", success["amount_inr"].sum())

os.makedirs("data/clean", exist_ok=True)
recharges.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)
print("\nsaved data/clean/recharges.csv", recharges.shape)
print("saved data/clean/plans.csv", plans.shape)
