from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from features import numeric_cols, categorical_cols, get_data, split_data, make_preprocessor

df = get_data()

print("Task 1 - class balance")
churned = df["churned"].sum()
print("churned:", churned, "of", len(df))
print("churn %:", round(churned / len(df) * 100, 2))
print("stayed:", len(df) - churned)

print("\nTask 2a - modelling table")
print("shape:", df.shape)
print("numeric features:", len(numeric_cols))
print("categorical features:", len(categorical_cols))
print("recency_days missing:", df["recency_days"].isnull().sum())
no_rows = (df["n_success_6m"] == 0) & (df["n_failed_6m"] == 0)
print("subscribers with no recharge rows:", no_rows.sum())
print(df[["n_success_6m", "n_failed_6m", "recency_days"]].describe().round(2))

X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, numeric_cols + categorical_cols)
print("\nTask 2b - split")
print("train:", len(X_train), "churners:", y_train.sum())
print("validation:", len(X_val), "churners:", y_val.sum())
print("test:", len(X_test), "churners:", y_test.sum())

print("\nTask 2c - leakage experiment (validation set)")

leaky_num = numeric_cols + ["next_cycle_recharge_inr"]
leaky_cat = categorical_cols + ["closure_request_logged"]
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, leaky_num + leaky_cat)
model = Pipeline([
    ("prep", make_preprocessor(leaky_num, leaky_cat)),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])
model.fit(X_train, y_train)
pred = model.predict(X_val)
print("with leakage: accuracy", round(accuracy_score(y_val, pred), 3), "F1", round(f1_score(y_val, pred), 3))

X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, numeric_cols + categorical_cols)
model = Pipeline([
    ("prep", make_preprocessor(numeric_cols, categorical_cols)),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])
model.fit(X_train, y_train)
pred = model.predict(X_val)
print("without leakage: accuracy", round(accuracy_score(y_val, pred), 3), "F1", round(f1_score(y_val, pred), 3))
