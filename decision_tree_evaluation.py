"""
Week 04 independent practical: controlled decision-tree evaluation.

Protocol:
- Wine data: built-in scikit-learn dataset (178 rows, 13 numeric features).
- Stratified split: 60% training, 20% development, 20% final test.
- Compare depths 1, 3, 5 with 5-fold CV on training data.
- Compare shallow and unrestricted trees on train vs development.
- Tune max_depth and min_samples_leaf with 5-fold CV on training data.
  These validation folds act as development folds; the outer development
  split is kept for an additional generalization check.
- Refit selected settings on train + development, then evaluate test once.
"""

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_validate, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, precision_recall_fscore_support,
    mean_absolute_error, mean_squared_error, r2_score
)

RANDOM_STATE = 42

def main():
    wine = load_wine()
    X, y = wine.data, wine.target

    # 60% train, 20% development, 20% test; stratification preserves class mix.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=RANDOM_STATE, stratify=y
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50,
        random_state=RANDOM_STATE, stratify=y_temp
    )

    print("DATA AND SPLIT")
    print(f"Total samples: {len(X)} | features: {X.shape[1]}")
    print(f"Train: {len(X_train)} | Development: {len(X_dev)} | Test: {len(X_test)}")
    print("Class names:", list(wine.target_names))
    print("Pipeline: raw numeric features -> DecisionTreeClassifier (no scaling needed)")

    print("\nDEPTH COMPARISON: 1, 3, 5 (5-fold CV on training partition)")
    for depth in [1, 3, 5]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores = cross_validate(
            model, X_train, y_train, cv=5, scoring="f1_macro",
            return_train_score=True
        )
        print(
            f"depth={depth}: train_macro_f1={scores['train_score'].mean():.3f}, "
            f"validation_macro_f1={scores['test_score'].mean():.3f}, "
            f"validation_sd={scores['test_score'].std():.3f}"
        )

    print("\nSHALLOW VS UNRESTRICTED: fit on train, score on train and development")
    for label, depth in [("shallow", 1), ("unrestricted", None)]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        dev_acc = accuracy_score(y_dev, model.predict(X_dev))
        train_f1 = f1_score(y_train, model.predict(X_train), average="macro")
        dev_f1 = f1_score(y_dev, model.predict(X_dev), average="macro")
        print(
            f"{label} (max_depth={depth}): train_accuracy={train_acc:.3f}, "
            f"dev_accuracy={dev_acc:.3f}, train_macro_f1={train_f1:.3f}, "
            f"dev_macro_f1={dev_f1:.3f}"
        )

    print("\nGRID SEARCH: development folds within training partition")
    param_grid = {
        "max_depth": [2, 3, 4, 5, None],
        "min_samples_leaf": [1, 2, 4]
    }
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=5,
        scoring="f1_macro",
        refit=True,
        n_jobs=None
    )
    search.fit(X_train, y_train)
    print("Candidate results (mean CV macro-F1):")
    for params, mean_score, std_score in zip(
        search.cv_results_["params"],
        search.cv_results_["mean_test_score"],
        search.cv_results_["std_test_score"]
    ):
        print(f"  {params}: {mean_score:.3f} (+/- {std_score:.3f})")
    print("Selected configuration:", search.best_params_)
    print(f"Best CV macro-F1: {search.best_score_:.3f}")

    selected = DecisionTreeClassifier(
        **search.best_params_, random_state=RANDOM_STATE
    )
    # Refit on all non-test data after selection; test remains untouched.
    X_development_pool = np.vstack([X_train, X_dev])
    y_development_pool = np.concatenate([y_train, y_dev])
    selected.fit(X_development_pool, y_development_pool)
    test_pred = selected.predict(X_test)

    cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2])
    print("\nFINAL HELD-OUT TEST RESULTS")
    print("Selected tree:", selected)
    print("Confusion matrix (rows=true, columns=predicted; labels 0,1,2):")
    print(cm)
    print("Confusion matrix total:", int(cm.sum()), "| test sample count:", len(y_test))
    print(f"Test accuracy: {accuracy_score(y_test, test_pred):.3f}")
    print(f"Test macro-F1: {f1_score(y_test, test_pred, average='macro'):.3f}")
    print("Per-class precision / recall / F1 / support:")
    print(classification_report(
        y_test, test_pred, labels=[0, 1, 2],
        target_names=wine.target_names, zero_division=0
    ))

    # Identify and explain one actual class error if one occurred.
    mistakes = np.flatnonzero(test_pred != y_test)
    if len(mistakes):
        i = int(mistakes[0])
        print(
            f"Example mistake: test row {i} was actually "
            f"{wine.target_names[y_test[i]]} but predicted "
            f"{wine.target_names[test_pred[i]]}."
        )
    else:
        print("No test mistakes occurred in this run; inspect off-diagonal matrix cells.")

    print("\nMANUAL METRIC CHECK")
    # Class 1 precision/recall computed from final confusion matrix.
    tp = cm[1, 1]
    fp = cm[:, 1].sum() - tp
    fn = cm[1, :].sum() - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    print(f"Class 1 precision={precision:.3f}; recall={recall:.3f}")
    print("Check: confusion matrix total equals held-out test count:",
          cm.sum() == len(y_test))

    print("\nSEPARATE REGRESSION METRICS EXAMPLE")
    actual = np.array([12.0, 18.0, 24.0, 30.0])
    predicted = np.array([10.0, 20.0, 22.0, 34.0])
    print(f"MAE: {mean_absolute_error(actual, predicted):.3f}")
    print(f"MSE: {mean_squared_error(actual, predicted):.3f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(actual, predicted)):.3f}")
    print(f"R2: {r2_score(actual, predicted):.4f}")

    print("\nBOUNDARY / FAILURE TESTS")
    # Empty input should be rejected clearly by sklearn; record actual behavior.
    try:
        DecisionTreeClassifier(random_state=RANDOM_STATE).fit(
            np.empty((0, X.shape[1])), np.array([])
        )
    except ValueError as exc:
        print("T1 empty training input: correctly raised ValueError.")
        print("   Message:", str(exc).splitlines()[0])

    # Single-row prediction is a valid shape check after fitting.
    one_prediction = selected.predict(X_test[:1])
    print("T2 single-row prediction: output shape =", one_prediction.shape,
          "| valid class =", int(one_prediction[0]) in [0, 1, 2])

    # Regression exact MAE boundary/sanity check.
    small_mae = mean_absolute_error([2, 4, 8], [2, 5, 5])
    print(f"T3 numeric MAE check: actual={small_mae:.6f}, expected={4/3:.6f}, "
          f"pass={np.isclose(small_mae, 4/3)}")

    print("\nWHY TEST IS NOT USED FOR TUNING")
    print("The test split is reserved for one final, unbiased estimate. "
          "Choosing parameters based on test scores leaks test information "
          "into model selection and makes the reported result optimistic.")

if __name__ == "__main__":
    main()
