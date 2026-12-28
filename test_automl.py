import numpy as np
import pandas as pd

from mglearn import automl
from mglearn.cli import main


def _frame(n=60):
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"a": rng.normal(size=n), "city": rng.choice(["x", "y"], n)})
    df["label"] = np.where(df.a > 0, "yes", "no")
    df.loc[0, "a"] = np.nan
    df.loc[1, "city"] = None
    return df


def test_compare_report_and_predict(tmp_path):
    csv = str(tmp_path / "d.csv")
    _frame().to_csv(csv, index=False)
    kind, rows = automl.compare(*automl.load_csv(csv, "label"), cv=3)
    assert kind == "classification"
    assert rows[0][0] != "baseline"

    model, preds, report = (str(tmp_path / n) for n in ("m.joblib", "p.csv", "r.html"))
    main(["train", csv, "--target", "label", "--out", model])
    new = _frame(10).drop(columns="label")
    new.loc[2, "city"] = "never-seen"
    new_csv = str(tmp_path / "new.csv")
    new.to_csv(new_csv, index=False)
    main(["predict", model, new_csv, "--out", preds])
    assert len(pd.read_csv(preds)["prediction"]) == 10

    main(["report", csv, "--target", "label", "--cv", "3", "--out", report])
    assert "Feature importance" in open(report, encoding="utf-8").read()


def test_regression_report(tmp_path):
    csv = str(tmp_path / "d.csv")
    df = _frame().drop(columns="label")
    df["value"] = df.a.fillna(0) * 3 + np.arange(len(df)) * 0.01
    df.to_csv(csv, index=False)
    automl.write_report(csv, "value", str(tmp_path / "r.html"), cv=3)
    assert (tmp_path / "r.html").stat().st_size > 1000
