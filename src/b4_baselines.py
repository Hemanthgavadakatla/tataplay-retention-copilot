from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from features import numeric_cols, categorical_cols, get_data, split_data, make_preprocessor

df = get_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, numeric_cols + categorical_cols)

baseline = Pipeline([("prep", make_preprocessor(numeric_cols, categorical_cols)),
                     ("model", DummyClassifier(strategy="most_frequent"))])
baseline.fit(X_train, y_train)
pred = baseline.predict(X_val)
print("majority baseline")
print("accuracy:", round(accuracy_score(y_val, pred), 3))
print("F1:", round(f1_score(y_val, pred, zero_division=0), 3))

logreg = Pipeline([("prep", make_preprocessor(numeric_cols, categorical_cols)),
                   ("model", LogisticRegression(max_iter=1000))])
logreg.fit(X_train, y_train)
pred = logreg.predict(X_val)
print("\nlogistic regression")
print("accuracy:", round(accuracy_score(y_val, pred), 3))
print("precision:", round(precision_score(y_val, pred), 3))
print("recall:", round(recall_score(y_val, pred), 3))
print("F1:", round(f1_score(y_val, pred), 3))

tree = Pipeline([("prep", make_preprocessor(numeric_cols, categorical_cols)),
                 ("model", DecisionTreeClassifier(random_state=42))])
tree.fit(X_train, y_train)
print("\ndecision tree (no limit)")
print("train accuracy:", round(accuracy_score(y_train, tree.predict(X_train)), 3))
print("validation F1:", round(f1_score(y_val, tree.predict(X_val)), 3))

forest = Pipeline([("prep", make_preprocessor(numeric_cols, categorical_cols)),
                   ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
forest.fit(X_train, y_train)
print("\nrandom forest (default)")
print("train accuracy:", round(accuracy_score(y_train, forest.predict(X_train)), 3))
print("validation F1:", round(f1_score(y_val, forest.predict(X_val)), 3))

print("\ndepth  train_acc  val_f1")
best_depth = 0
best_f1 = 0
for depth in range(1, 11):
    tree = Pipeline([("prep", make_preprocessor(numeric_cols, categorical_cols)),
                     ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))])
    tree.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, tree.predict(X_train))
    val_f1 = f1_score(y_val, tree.predict(X_val))
    print(depth, " ", round(train_acc, 3), " ", round(val_f1, 3))
    if val_f1 > best_f1:
        best_f1 = val_f1
        best_depth = depth

print("best depth:", best_depth, "F1:", round(best_f1, 3))
