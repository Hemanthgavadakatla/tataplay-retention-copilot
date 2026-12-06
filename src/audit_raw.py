import pandas as pd

subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

print(subscribers.head())
print(recharges.head())


def audit(df, name):
    print("\n----", name, "----")
    print("shape:", df.shape)
    missing = df.isnull().sum()
    report = pd.DataFrame({
        "dtype": df.dtypes,
        "missing_count": missing,
        "missing_pct": round(missing * 100 / len(df), 2),
    })
    print(report)


audit(subscribers, "subscribers")

age = pd.to_numeric(subscribers["age"], errors="coerce")
wrong_age = subscribers[(age < 10) | (age > 100)]

print("\nduplicate rows:", subscribers.duplicated().sum())
print("distinct ids:", subscribers["subscriber_id"].nunique())
print("blank ages:", subscribers["age"].isnull().sum())
print("ages outside 10-100:", len(wrong_age), list(wrong_age["age"]))
print("blank payment mode:", subscribers["payment_mode"].isnull().sum())
print("city spellings:", subscribers["city"].nunique())
print(subscribers["city"].value_counts())
print("auto renew spellings:", subscribers["auto_renew"].nunique(), list(subscribers["auto_renew"].unique()))
print("blank next cycle recharge:", subscribers["next_cycle_recharge_inr"].isnull().sum())


audit(recharges, "recharges")

amount = pd.to_numeric(recharges["amount_inr"], errors="coerce")
not_number = recharges[amount.isnull()]
unknown = recharges[~recharges["subscriber_id"].isin(subscribers["subscriber_id"])]

print("\nduplicate rows:", recharges.duplicated().sum())
print("distinct ids:", recharges["recharge_id"].nunique())
print("amounts not plain numbers:", len(not_number), list(not_number["amount_inr"].head()))
print("status spellings:", recharges["status"].nunique(), list(recharges["status"].unique()))
print("rows with unknown subscriber:", len(unknown), list(unknown["subscriber_id"].unique()))
