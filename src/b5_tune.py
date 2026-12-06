import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV

from features import numeric_cols, categorical_cols, get_data, split_data, make_preprocessor

df = get_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, numeric_cols + categorical_cols)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logreg = Pipeline([("prep", make_preprocessor(numeric_cols, categorical_cols)),
                   ("model", LogisticRegression(max_iter=1000))])
logreg_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}

lr_search = GridSearchCV(logreg, logreg_grid, cv=cv, scoring="f1")
lr_search.fit(X_train, y_train)
best = lr_search.best_index_
print("logistic regression")
print("combinations:", 5, "fits:", 5 * 5)
print("best params:", lr_search.best_params_)
print("best CV F1:", round(lr_search.best_score_, 3))
print("std:", round(lr_search.cv_results_["std_test_score"][best], 3))
for i in range(5):
    print("  ", lr_search.cv_results_["params"][i], round(lr_search.cv_results_["mean_test_score"][i], 3))

forest = Pipeline([("prep", make_preprocessor(numeric_cols, categorical_cols)),
                   ("model", RandomForestClassifier(random_state=42))])
forest_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5],
}

rf_search = GridSearchCV(forest, forest_grid, cv=cv, scoring="f1")
rf_search.fit(X_train, y_train)
best = rf_search.best_index_
print("\nrandom forest")
print("combinations:", 3 * 5 * 3, "fits:", 3 * 5 * 3 * 5)
print("best params:", rf_search.best_params_)
print("best CV F1:", round(rf_search.best_score_, 3))
print("std:", round(rf_search.cv_results_["std_test_score"][best], 3))

os.makedirs("outputs", exist_ok=True)
joblib.dump({"logistic regression": lr_search.best_estimator_, "random forest": rf_search.best_estimator_},
            "outputs/tuned_models.joblib")
print("\nsaved outputs/tuned_models.joblib")
