"""Compare models, predict with a saved model and write HTML reports for any CSV."""
import base64
import html
import io

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

MODEL_NAMES = ["knn", "logreg", "tree", "forest", "boost", "svm"]


def load_csv(path, target):
    df = pd.read_csv(path)
    if target not in df.columns:
        raise SystemExit(f"Column '{target}' not found. Columns: {', '.join(map(str, df.columns))}")
    df = df.dropna(subset=[target])
    if len(df) < 4:
        raise SystemExit("Need at least 4 rows with a target value.")
    X, y = df.drop(columns=[target]), df[target]
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise SystemExit("No feature columns left after removing the target.")
    return X, y


def task_kind(y):
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return "classification"
    if y.nunique() <= 10 and (y % 1 == 0).all():
        return "classification"
    return "regression"


def _estimator(name, classification):
    table = {
        "baseline": (DummyClassifier(), DummyRegressor()),
        "knn": (KNeighborsClassifier(), KNeighborsRegressor()),
        "logreg": (LogisticRegression(max_iter=2000), Ridge()),
        "tree": (DecisionTreeClassifier(max_depth=5, random_state=0),
                 DecisionTreeRegressor(max_depth=5, random_state=0)),
        "forest": (RandomForestClassifier(n_estimators=200, random_state=0),
                   RandomForestRegressor(n_estimators=200, random_state=0)),
        "boost": (HistGradientBoostingClassifier(random_state=0),
                  HistGradientBoostingRegressor(random_state=0)),
        "svm": (SVC(), SVR()),
    }
    if name not in table:
        raise SystemExit(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_NAMES)}")
    return table[name][0 if classification else 1]


def make_pipeline(name, X, classification):
    """Preprocessing is inside the pipeline, so cross-validation does not leak data."""
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    text = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("text", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                    sparse_output=False))]), text),
    ])
    model = _estimator(name, classification)
    if name == "knn":
        model.set_params(n_neighbors=min(5, max(1, len(X) // 2)))
    return Pipeline([("prep", prep), ("model", model)])


def _prepare(X):
    """Text columns as plain objects with NaN for missing values."""
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def _splitter(y, classification, cv):
    if classification:
        smallest = int(y.value_counts().min())
        if y.nunique() < 2:
            raise SystemExit("The target has only one class.")
        if smallest >= 2:
            return StratifiedKFold(max(2, min(cv, smallest)), shuffle=True, random_state=0)
    return KFold(max(2, min(cv, len(y) // 2)), shuffle=True, random_state=0)


def compare(X, y, cv=5):
    """Return (kind, rows); rows are (model, mean, std), best first, baseline included."""
    X = _prepare(X)
    kind = task_kind(y)
    classification = kind == "classification"
    split = _splitter(y, classification, cv)
    rows = []
    for name in ["baseline"] + MODEL_NAMES:
        try:
            s = cross_val_score(make_pipeline(name, X, classification), X, y,
                                cv=split, error_score="raise")
        except ValueError as exc:
            print(f"skipped {name}: {exc}")
            continue
        rows.append((name, float(s.mean()), float(s.std())))
    rows.sort(key=lambda r: r[1], reverse=True)
    return kind, rows


def fit_model(X, y, name, cv=5):
    """Return (fitted pipeline, mean CV score, kind)."""
    X = _prepare(X)
    kind = task_kind(y)
    classification = kind == "classification"
    pipe = make_pipeline(name, X, classification)
    scores = cross_val_score(pipe, X, y, cv=_splitter(y, classification, cv))
    pipe.fit(X, y)
    return pipe, float(scores.mean()), kind


def predict_csv(model_path, csv_path):
    """Return the CSV as a DataFrame with a 'prediction' column.

    Only load model files you created yourself: joblib files can run code.
    """
    import joblib
    bundle = joblib.load(model_path)
    if "features" not in bundle:
        raise SystemExit("This model was saved by an older version. Train it again.")
    df = pd.read_csv(csv_path)
    missing = [c for c in bundle["features"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {', '.join(map(str, missing))}")
    out = df.copy()
    out["prediction"] = bundle["model"].predict(_prepare(df[bundle["features"]]))
    return out


def _png(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<img alt="chart" src="data:image/png;base64,{data}">'


def write_report(csv_path, target, out="report.html", cv=5):
    """Write a single-file HTML report and return the name of the best model."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    X, y = load_csv(csv_path, target)
    X = _prepare(X)
    kind, rows = compare(X, y, cv)
    classification = kind == "classification"
    best = next(r[0] for r in rows if r[0] != "baseline")
    split = _splitter(y, classification, cv)
    pred = cross_val_predict(make_pipeline(best, X, classification), X, y, cv=split)

    fig, ax = plt.subplots(figsize=(5, 4))
    if classification:
        ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, colorbar=False,
                                                xticks_rotation=45)
    else:
        ax.scatter(y, pred, s=15, alpha=0.6)
        ends = [min(y.min(), pred.min()), max(y.max(), pred.max())]
        ax.plot(ends, ends, "k--", linewidth=1)
        ax.set_xlabel("actual")
        ax.set_ylabel("predicted")
    result_chart = _png(fig)

    importance_chart = "<p>Too few rows to measure feature importance.</p>"
    if len(y) >= 20:
        stratify = y if classification and y.value_counts().min() >= 2 else None
        try:
            parts = train_test_split(X, y, random_state=0, stratify=stratify)
        except ValueError:
            parts = train_test_split(X, y, random_state=0)
        X_train, X_test, y_train, y_test = parts
        pipe = make_pipeline(best, X, classification).fit(X_train, y_train)
        imp = permutation_importance(pipe, X_test, y_test, n_repeats=10, random_state=0)
        order = np.argsort(imp.importances_mean)[-15:]
        fig, ax = plt.subplots(figsize=(5, 0.35 * len(order) + 1))
        ax.barh([str(X.columns[i]) for i in order], imp.importances_mean[order])
        ax.set_xlabel("score drop when shuffled")
        importance_chart = _png(fig)

    metric = "accuracy" if classification else "R²"
    table = "".join(f"<tr><td>{n}</td><td>{m:.3f}</td><td>±{s:.3f}</td></tr>"
                    for n, m, s in rows)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ML report</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;max-width:640px}}
img{{max-width:100%;background:#fff}}td,th{{padding:4px 12px;text-align:left}}</style>
</head><body>
<h1>ML report: {html.escape(str(target))}</h1>
<p>{len(y)} rows, {X.shape[1]} features, {kind}. Best model: <b>{best}</b>.</p>
<h2>Model comparison</h2>
<table><tr><th>model</th><th>{metric}</th><th>spread</th></tr>{table}</table>
<p>"baseline" ignores the features. A useful model should clearly beat it.</p>
<h2>Cross-validated predictions</h2>{result_chart}
<h2>Feature importance</h2>{importance_chart}
</body></html>"""
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    return best


def fill_missing_target(csv_path, target, cv=5):
    """Predict the empty target cells from the rows that have a value.

    Returns (DataFrame, model name, CV score, baseline score). The DataFrame has a
    'predicted' column that marks the filled rows.
    """
    X, y = load_csv(csv_path, target)
    df = pd.read_csv(csv_path)
    empty = df[target].isna()
    if not empty.any():
        raise SystemExit(f"No empty cells in '{target}'. Leave the values to predict blank.")
    _, rows = compare(X, y, cv)
    scores = {name: mean for name, mean, _ in rows}
    best = next(name for name, _, _ in rows if name != "baseline")
    pipe = make_pipeline(best, _prepare(X), task_kind(y) == "classification")
    pipe.fit(_prepare(X), y)
    values = pipe.predict(_prepare(df.loc[empty, list(X.columns)]))
    out = df.copy()
    # A whole-number column with blanks is read as float; keep predictions compatible.
    if pd.api.types.is_bool_dtype(y):
        out[target] = out[target].astype(object)
    out.loc[empty, target] = values
    out["predicted"] = empty
    return out, best, scores[best], scores.get("baseline", float("nan"))
