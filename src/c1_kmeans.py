import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

subscribers = pd.read_csv("data/clean/subscribers.csv")
print("subscribers:", len(subscribers))

cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
X = StandardScaler().fit_transform(subscribers[cols])

print("K  inertia  silhouette")
for k in range(2, 9):
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X)
    print(k, round(kmeans.inertia_, 1), round(silhouette_score(X, labels), 3))
