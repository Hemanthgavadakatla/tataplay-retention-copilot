import os
import pandas as pd

subscribers = pd.read_csv("data/raw/subscribers.csv")
print("rows before:", len(subscribers))

subscribers = subscribers.drop_duplicates()
print("rows after removing duplicates:", len(subscribers))

old_city = subscribers["city"].copy()
subscribers["city"] = subscribers["city"].str.strip().str.lower()
subscribers["city"] = subscribers["city"].replace({
    "bangalore": "bengaluru",
    "bombay": "mumbai",
    "madras": "chennai",
    "calcutta": "kolkata",
    "new delhi": "delhi",
    "hyd": "hyderabad",
})
subscribers["city"] = subscribers["city"].str.title()
print("\ncity values changed:", (old_city != subscribers["city"]).sum())
print(subscribers["city"].value_counts())

old_auto = subscribers["auto_renew"].copy()
subscribers["auto_renew"] = subscribers["auto_renew"].str.strip().str.lower()
subscribers["auto_renew"] = subscribers["auto_renew"].replace({"y": "Yes", "yes": "Yes", "n": "No", "no": "No"})
print("\nauto_renew values changed:", (old_auto != subscribers["auto_renew"]).sum())
print(subscribers["auto_renew"].value_counts())

bad_age = (subscribers["age"] < 10) | (subscribers["age"] > 100)
print("\nages outside 10-100:", bad_age.sum())
subscribers.loc[bad_age, "age"] = None

print("\nmissing age:", subscribers["age"].isnull().sum())
print("missing payment_mode:", subscribers["payment_mode"].isnull().sum())

churned = subscribers["churned"].sum()
print("churned:", churned)
print("churn %:", round(churned / len(subscribers) * 100, 2))

os.makedirs("data/clean", exist_ok=True)
subscribers.to_csv("data/clean/subscribers.csv", index=False)
print("\nsaved data/clean/subscribers.csv", subscribers.shape)
