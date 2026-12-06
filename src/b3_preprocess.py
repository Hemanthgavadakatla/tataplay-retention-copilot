import numpy as np

from features import numeric_cols, categorical_cols, get_data, split_data, make_preprocessor

df = get_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, numeric_cols + categorical_cols)

prep = make_preprocessor(numeric_cols, categorical_cols)
prep.fit(X_train)

names = prep.get_feature_names_out()
print("output columns:", len(names))
print(list(names))

imputer = prep.named_transformers_["num"].named_steps["imputer"]
scaler = prep.named_transformers_["num"].named_steps["scaler"]
age_pos = numeric_cols.index("age")
tenure_pos = numeric_cols.index("tenure_months")

print("\nmedian age learned by the imputer:", imputer.statistics_[age_pos])
print("tenure mean learned by the scaler (train):", round(scaler.mean_[tenure_pos], 2))
print("tenure mean on all 2400 subscribers:", round(df["tenure_months"].mean(), 2))

print("\nmissing values before and after transform")
print("train:", X_train.isnull().sum().sum(), "->", np.isnan(prep.transform(X_train)).sum())
print("validation:", X_val.isnull().sum().sum(), "->", np.isnan(prep.transform(X_val)).sum())
print("test:", X_test.isnull().sum().sum(), "->", np.isnan(prep.transform(X_test)).sum())
