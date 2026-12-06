import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

subscribers = pd.read_csv("data/clean/subscribers.csv")
cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

scaler = StandardScaler()
X = scaler.fit_transform(subscribers[cols])
kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
subscribers["segment_id"] = kmeans.fit_predict(X)

profile = subscribers.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
)

premium = profile["mean_recharge"].idxmax()
at_risk = profile["churn_rate"].idxmax()

names = {}
for seg in profile.index:
    if seg == premium:
        names[seg] = "Premium"
    elif seg == at_risk:
        names[seg] = "At-Risk"
    elif profile.loc[seg, "mean_recharge"] < 400:
        names[seg] = "Budget Light Viewers"
    else:
        names[seg] = "Loyal Family"

profile["segment_name"] = profile.index.map(names)
subscribers["segment_name"] = subscribers["segment_id"].map(names)
print(profile.round(2))

print("\nnew subscriber: tenure 4, 15 hours, INR 520")
new = pd.DataFrame([[4, 15, 520]], columns=cols)
new_scaled = scaler.transform(new)[0]
print("scaled:", new_scaled.round(3))

distances = []
for seg in range(4):
    centre = kmeans.cluster_centers_[seg]
    d = np.sqrt(((new_scaled - centre) ** 2).sum())
    distances.append(d)
    print("distance to", seg, names[seg], round(d, 3))

nearest = int(np.argmin(distances))
predicted = int(kmeans.predict(new_scaled.reshape(1, -1))[0])
print("nearest by hand:", nearest, names[nearest])
print("kmeans.predict:", predicted, names[predicted])

os.makedirs("outputs", exist_ok=True)
subscribers[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("\nsaved outputs/segments.csv", len(subscribers))
