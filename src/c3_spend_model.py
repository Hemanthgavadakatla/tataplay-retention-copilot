import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

subscribers = pd.read_csv("data/clean/subscribers.csv")

viewing = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
print("(a) correlation")
corr = subscribers[viewing].corr()
print(corr.round(3))
print("\npairs above 0.9:")
for i in range(4):
    for j in range(i + 1, 4):
        if abs(corr.iloc[i, j]) > 0.9:
            print(viewing[i], "-", viewing[j], round(corr.iloc[i, j], 3))

features = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
            "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stayed = subscribers[subscribers["churned"] == 0]
X = stayed[features]
y = stayed["next_cycle_recharge_inr"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\n(b) train rows:", len(X_train), "test rows:", len(X_test))

alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

linear = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
linear_cv = cross_val_score(linear, X_train, y_train, cv=5, scoring="r2").mean()
linear.fit(X_train, y_train)

ridge_search = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
                            {"model__alpha": alphas}, cv=5, scoring="r2")
ridge_search.fit(X_train, y_train)
ridge = ridge_search.best_estimator_

lasso_search = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000))]),
                            {"model__alpha": alphas}, cv=5, scoring="r2")
lasso_search.fit(X_train, y_train)
lasso = lasso_search.best_estimator_

print("\nmodel  best_alpha  cv_r2  test_r2  mae  rmse")
for name, model, alpha, cv_r2 in [
    ("Linear", linear, "-", linear_cv),
    ("Ridge", ridge, ridge_search.best_params_["model__alpha"], ridge_search.best_score_),
    ("Lasso", lasso, lasso_search.best_params_["model__alpha"], lasso_search.best_score_),
]:
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    print(name, alpha, round(cv_r2, 4), round(r2, 4), round(mae, 2), round(rmse, 2))

coefs = pd.DataFrame(index=features)
coefs["Linear"] = linear.named_steps["model"].coef_
coefs["Ridge"] = ridge.named_steps["model"].coef_
coefs["Lasso"] = lasso.named_steps["model"].coef_
print("\ncoefficients")
print(coefs.round(3))

print("\n(c) Lasso zero coefficients:", list(coefs[coefs["Lasso"] == 0].index))

print("\n(d) stability of hours_watched_per_week coefficient")
hours_pos = features.index("hours_watched_per_week")
linear_list = []
ridge_list = []
for k in range(5):
    X_sub = X_train.sample(frac=0.8, random_state=k)
    y_sub = y_train.loc[X_sub.index]
    lin = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_sub, y_sub)
    rid = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(X_sub, y_sub)
    linear_list.append(lin.named_steps["model"].coef_[hours_pos])
    ridge_list.append(rid.named_steps["model"].coef_[hours_pos])
    print("sample", k, "linear", round(linear_list[-1], 3), "ridge", round(ridge_list[-1], 3))

print("linear std:", round(np.std(linear_list), 2), "(ddof=0)", round(np.std(linear_list, ddof=1), 2), "(ddof=1)")
print("ridge std:", round(np.std(ridge_list), 2), "(ddof=0)", round(np.std(ridge_list, ddof=1), 2), "(ddof=1)")

os.makedirs("outputs", exist_ok=True)
joblib.dump(ridge, "outputs/spend_ridge.joblib")
print("\nsaved outputs/spend_ridge.joblib")
