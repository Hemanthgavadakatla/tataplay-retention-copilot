import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_cols = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
]
categorical_cols = ["city", "plan_id", "payment_mode", "auto_renew"]


def build_features(subscribers, recharges):
    recharges = recharges.copy()
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])
    recharges = recharges[recharges["recharge_date"] <= "2026-03-31"]

    success = recharges[recharges["status"] == "success"]
    failed = recharges[recharges["status"] == "failed"]

    n_success = success.groupby("subscriber_id").size()
    n_failed = failed.groupby("subscriber_id").size()
    last_success = success.groupby("subscriber_id")["recharge_date"].max()
    recency = (pd.Timestamp("2026-03-31") - last_success).dt.days

    df = subscribers.copy()
    df["n_success_6m"] = df["subscriber_id"].map(n_success).fillna(0).astype(int)
    df["n_failed_6m"] = df["subscriber_id"].map(n_failed).fillna(0).astype(int)
    df["recency_days"] = df["subscriber_id"].map(recency)
    return df


def get_data():
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")
    return build_features(subscribers, recharges)


def split_data(df, cols):
    X = df[cols]
    y = df["churned"]
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor(num_cols, cat_cols):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
