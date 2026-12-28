import numpy as np
import pandas as pd

from mglearn import automl, explore
from mglearn.cli import main


def test_inspect_tune_cluster(tmp_path):
    rng = np.random.RandomState(0)
    a = np.r_[rng.normal(0, .3, 30), rng.normal(5, .3, 30)]
    df = pd.DataFrame({"id": [f"r{i}" for i in range(60)], "a": a, "same": 1,
                       "label": np.where(a > 2, "hi", "lo")})
    csv = str(tmp_path / "d.csv")
    df.to_csv(csv, index=False)

    notes = explore.inspect_csv(csv).set_index("column")["note"]
    assert "ID" in notes["id"] and "constant" in notes["same"]

    X, y = automl.load_csv(csv, "label")
    for name in automl.MODEL_NAMES:
        assert explore.tune(X[["a"]], y, name, cv=3)[1] > 0.9
    assert explore.tune(X[["a"]], pd.Series(a * 2 + .5), "logreg", cv=3)[1] > 0.9

    features = str(tmp_path / "f.csv")
    df.drop(columns="label").to_csv(features, index=False)
    out, k, _ = explore.cluster(features)
    assert k == 2 and out["cluster"].nunique() == 2

    main(["inspect", csv])
    main(["tune", csv, "--target", "label", "--model", "tree", "--out", str(tmp_path / "m.joblib")])
    main(["cluster", features, "--out", str(tmp_path / "c.csv")])
