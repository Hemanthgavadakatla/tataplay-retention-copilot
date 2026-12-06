import json
import joblib
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

from features import numeric_cols, categorical_cols, get_data, split_data

df = get_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, numeric_cols + categorical_cols)
models = joblib.load("outputs/tuned_models.joblib")

thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
              0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def get_cost(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return 1200 * fn + 300 * fp


print("Step 1 - threshold search on validation")
chosen = {}
for name in models:
    proba = models[name].predict_proba(X_val)[:, 1]
    best_t = None
    best_cost = None
    print("\n" + name)
    for t in thresholds:
        pred = (proba >= t).astype(int)
        cost = get_cost(y_val, pred)
        print("  threshold", t, "cost", cost)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_t = t
    print("  cheapest:", best_t, "cost", best_cost)
    chosen[name] = {"threshold": best_t, "val_cost": int(best_cost)}

if chosen["random forest"]["val_cost"] <= chosen["logistic regression"]["val_cost"]:
    selected = "random forest"
else:
    selected = "logistic regression"
print("\nselected on validation cost:", selected)

print("\nStep 2 - test set, used once")
print("no action cost:", 1200 * y_test.sum())
print("offer everybody cost:", 300 * (len(y_test) - y_test.sum()))

for name in models:
    t = chosen[name]["threshold"]
    proba = models[name].predict_proba(X_test)[:, 1]
    pred = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    cost = get_cost(y_test, pred)
    print("\n" + name, "threshold", t)
    print("  TN", tn, "FP", fp, "FN", fn, "TP", tp)
    print("  precision", round(precision_score(y_test, pred), 3))
    print("  recall", round(recall_score(y_test, pred), 3))
    print("  F1", round(f1_score(y_test, pred), 3))
    print("  cost", cost, "=", round(cost / (1200 * y_test.sum()) * 100), "% of no action")
    if name == selected:
        print("  cost <= 74160:", cost <= 74160)
        print("  recall >= 0.55:", recall_score(y_test, pred) >= 0.55)
        print("  F1 >= 0.50:", f1_score(y_test, pred) >= 0.50)

f = open("outputs/selected_model.json", "w")
json.dump({"selected": selected, "thresholds": chosen}, f, indent=2)
f.close()
print("\nsaved outputs/selected_model.json")
