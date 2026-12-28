"""Check a CSV, tune a model and group rows into clusters."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV

from mglearn import automl

GRIDS = {
    "knn": {"model__n_neighbors": [1, 3, 5, 9, 15]},
    "logreg": {"model__C": [0.01, 0.1, 1, 10, 100]},
    "tree": {"model__max_depth": [2, 3, 5, 8, None]},
    "forest": {"model__max_depth": [3, 8, None], "model__min_samples_leaf": [1, 3, 10]},
    "boost": {"model__learning_rate": [0.03, 0.1, 0.3], "model__max_leaf_nodes": [7, 31]},
    "svm": {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.01, 0.1]},
}


def inspect_csv(path):
    """Return one row per column with type, missing count, unique count and a warning."""
    df = pd.read_csv(path)
    rows = []
    for c in df.columns:
        s = df[c]
        unique, missing = int(s.nunique()), int(s.isna().sum())
        if unique <= 1:
            note = "constant: drop it"
        elif unique == len(df) and not pd.api.types.is_float_dtype(s):
            note = "all different: looks like an ID"
        elif missing > len(df) / 2:
            note = "more than half missing"
        else:
            note = ""
        rows.append({"column": c, "type": str(s.dtype), "missing": missing,
                     "unique": unique, "note": note})
    return pd.DataFrame(rows)


def tune(X, y, name="forest", cv=5):
    """Grid search. Return (fitted pipeline, best CV score, best parameters).

    The best score is a little optimistic because it was used to pick the settings.
    """
    X = automl._prepare(X)
    classification = automl.task_kind(y) == "classification"
    split = automl._splitter(y, classification, cv)
    grid = dict(GRIDS[name])
    if name == "logreg" and not classification:
        grid = {"model__alpha": [0.01, 0.1, 1, 10, 100]}
    if name == "knn":
        smallest_fold = len(y) - int(np.ceil(len(y) / split.get_n_splits()))
        grid["model__n_neighbors"] = [k for k in grid["model__n_neighbors"] if k <= smallest_fold] or [1]
    search = GridSearchCV(automl.make_pipeline(name, X, classification), grid, cv=split)
    search.fit(X, y)
    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, float(search.best_score_), params


def cluster(path, k=None, max_k=8):
    """Return (DataFrame with a 'cluster' column, k, silhouette score).

    Without k, the k from 2 to max_k with the best silhouette score is used.
    """
    df = pd.read_csv(path)
    X = automl._prepare(df.dropna(axis=1, how="all"))
    # Columns that are different on every row (names, IDs) say nothing about groups.
    X = X[[c for c in X.columns
           if pd.api.types.is_float_dtype(X[c]) or 1 < X[c].nunique() < len(X)]]
    if X.shape[1] == 0 or len(X) < 3:
        raise SystemExit("Need at least 3 rows and one usable column.")
    Z = automl.make_pipeline("tree", X, False).named_steps["prep"].fit_transform(X)
    distinct = len(np.unique(Z, axis=0))
    choices = [k] if k else range(2, max_k + 1)
    best = None
    for n in choices:
        if not 2 <= n <= min(distinct, len(X) - 1):
            continue
        labels = KMeans(n, n_init=10, random_state=0).fit_predict(Z)
        score = float(silhouette_score(Z, labels))
        if best is None or score > best[2]:
            best = (labels, n, score)
    if best is None:
        raise SystemExit("Cannot form that many clusters from this data.")
    out = df.copy()
    out["cluster"] = best[0]
    return out, best[1], best[2]
