"""Classify text from a CSV and find unusual rows."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from mglearn import automl

# The default scikit-learn token pattern breaks Gurmukhi words at vowel signs,
# so split on spaces and punctuation instead.
TOKENS = r"[^\s.,;:!?\"'()\[\]{}<>|/\\।॥-]+"


def _to_text(X):
    return X.iloc[:, 0].fillna("").astype(str)


def train_text(path, column, target, cv=5):
    """Return (fitted pipeline, mean CV accuracy, {class: top words})."""
    df = pd.read_csv(path)
    for name in (column, target):
        if name not in df.columns:
            raise SystemExit(f"Column '{name}' not found. Columns: {', '.join(df.columns)}")
    if column == target:
        raise SystemExit("The text column and the target must be different.")
    df = df.dropna(subset=[column, target])
    if len(df) < 4:
        raise SystemExit("Need at least 4 rows.")
    X, y = df[[column]], df[target]
    pipe = Pipeline([
        ("text", FunctionTransformer(_to_text)),
        ("tfidf", TfidfVectorizer(token_pattern=TOKENS, ngram_range=(1, 2))),
        ("model", LogisticRegression(C=10, max_iter=2000)),
    ])
    score = float(cross_val_score(pipe, X, y, cv=automl._splitter(y, True, cv)).mean())
    pipe.fit(X, y)
    words = pipe.named_steps["tfidf"].get_feature_names_out()
    model = pipe.named_steps["model"]
    coef = model.coef_
    if len(model.classes_) == 2:
        coef = np.vstack([-coef[0], coef[0]])
    top = {label: list(words[np.argsort(row)[::-1][:8]])
           for label, row in zip(model.classes_, coef)}
    return pipe, score, top


def outliers(path, fraction=0.05):
    """Return the CSV with 'outlier_score' (higher is stranger) and 'outlier' columns,
    strangest rows first. About `fraction` of the rows are marked."""
    if not 0 < fraction <= 0.5:
        raise SystemExit("The fraction must be above 0 and at most 0.5.")
    df = pd.read_csv(path)
    X = automl._prepare(df.dropna(axis=1, how="all"))
    X = X[[c for c in X.columns
           if pd.api.types.is_float_dtype(X[c]) or 1 < X[c].nunique() < len(X)]]
    if X.shape[1] == 0 or len(X) < 8:
        raise SystemExit("Need at least 8 rows and one usable column.")
    Z = automl.make_pipeline("tree", X, False).named_steps["prep"].fit_transform(X)
    forest = IsolationForest(random_state=0, contamination=fraction).fit(Z)
    out = df.copy()
    out["outlier_score"] = -forest.score_samples(Z)
    out["outlier"] = forest.predict(Z) == -1
    return out.sort_values("outlier_score", ascending=False)
