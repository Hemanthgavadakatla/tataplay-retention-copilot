import json
import joblib
import pandas as pd

from features import numeric_cols, categorical_cols, get_data, split_data

df = get_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, numeric_cols + categorical_cols)

models = joblib.load("outputs/tuned_models.joblib")
f = open("outputs/selected_model.json")
selected = json.load(f)["selected"]
f.close()

forest = models["random forest"]
names = forest.named_steps["prep"].get_feature_names_out()
importance = pd.Series(forest.named_steps["model"].feature_importances_, index=names)
print("random forest top 5 features")
print(importance.sort_values(ascending=False).head(5).round(3))

logreg = models["logistic regression"]
names = logreg.named_steps["prep"].get_feature_names_out()
coef = pd.Series(logreg.named_steps["model"].coef_[0], index=names)
print("\nlogistic regression coefficients")
print(coef[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m",
            "num__recency_days", "cat__auto_renew_No"]].round(2))

model = models[selected]
joblib.dump(model, "outputs/churn_model.joblib")
loaded = joblib.load("outputs/churn_model.joblib")
print("\nsaved outputs/churn_model.joblib:", selected)

before = model.predict_proba(X_test)[:, 1]
after = loaded.predict_proba(X_test)[:, 1]
print("same probabilities after reload:", (before == after).all())
print("same predictions after reload:", (model.predict(X_test) == loaded.predict(X_test)).all())

scores = pd.DataFrame()
scores["subscriber_id"] = df.loc[X_test.index, "subscriber_id"]
scores["churn_probability"] = after
scores["churned"] = y_test
scores.to_csv("outputs/test_scores.csv", index=False)
print("\nsaved outputs/test_scores.csv", scores.shape)
print(scores.head())
