"""Strict nested regression for the corrected-input sensitivity study."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def splits(n: int, groups: np.ndarray | None, seed: int, folds: int):
    if groups is None:
        cv = KFold(min(n, folds), shuffle=True, random_state=seed)
    else:
        count = len(np.unique(groups))
        if count < 2:
            raise ValueError("At least two training groups are required")
        cv = GroupKFold(min(count, folds), shuffle=True, random_state=seed)
    return list(cv.split(np.arange(n), groups=groups))


def nested_ridge(X, y, modality, groups=None, seeds=(20261025, 20261026, 20261027)):
    """Five outer folds, three inner folds; fixed ridge family, alpha selection.

    This intentionally does not claim model-family selection or a ceiling.
    """
    X, y = np.asarray(X), np.asarray(y, dtype=float)
    groups = None if groups is None else np.asarray(groups).astype(str)
    predictions, selections, memberships = [], [], []
    for seed in seeds:
        pred = np.full(len(y), np.nan)
        null = np.full(len(y), np.nan)
        for fold, (train, test) in enumerate(splits(len(y), groups, seed, 5)):
            train_groups = None if groups is None else groups[train]
            inner = splits(len(train), train_groups, seed + fold, 3)
            if groups is not None and set(groups[train]) & set(groups[test]):
                raise AssertionError("Outer group leakage")
            for a, b in inner:
                if train_groups is not None and set(train_groups[a]) & set(train_groups[b]):
                    raise AssertionError("Inner group leakage")
            if modality == "text":
                steps = [("text", TfidfVectorizer(max_features=8000, ngram_range=(1, 2)))]
            elif modality == "combined":
                steps = [("features", ColumnTransformer([
                    ("text", TfidfVectorizer(max_features=8000, ngram_range=(1, 2)), 0),
                    ("scale", StandardScaler(), list(range(1, X.shape[1]))),
                ]))]
            else:
                steps = [("scale", StandardScaler())]
            if modality == "selected_scalar":
                steps.append(("select", SelectKBest(f_regression, k=1)))
            steps.append(("ridge", Ridge(solver="lsqr")))
            search = GridSearchCV(Pipeline(steps), {"ridge__alpha": [0.1, 1.0, 10.0, 100.0]},
                                  cv=inner, scoring="neg_mean_squared_error", error_score="raise", n_jobs=1)
            search.fit(X[train], y[train])
            pred[test] = search.predict(X[test])
            null[test] = y[train].mean()
            selected = -1
            if modality == "selected_scalar":
                selected = int(search.best_estimator_["select"].get_support(indices=True)[0])
            selections.append({"seed": seed, "fold": fold, "alpha": search.best_params_["ridge__alpha"],
                               "inner_mse": -search.best_score_, "selected_feature_index": selected,
                               "n_train": len(train), "n_test": len(test), "n_inner_folds": len(inner)})
            memberships.extend({"seed": seed, "index": int(i), "outer_fold": fold} for i in test)
        if not np.isfinite(pred).all():
            raise AssertionError("Incomplete OOF predictions")
        predictions.append(pd.DataFrame({"index": np.arange(len(y)), "seed": seed,
                                         "target": y, "prediction": pred, "null_prediction": null}))
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(selections), pd.DataFrame(memberships)
