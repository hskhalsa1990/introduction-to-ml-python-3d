import numpy as np
import pandas as pd

from mglearn import textml
from mglearn.cli import main


def test_punjabi_text_train_and_predict(tmp_path):
    df = pd.DataFrame({"text": ["ਬਹੁਤ ਵਧੀਆ ਫ਼ਿਲਮ", "ਬਿਲਕੁਲ ਬੇਕਾਰ ਕਹਾਣੀ"] * 10,
                       "mood": ["ਚੰਗਾ", "ਮਾੜਾ"] * 10})
    csv = str(tmp_path / "t.csv")
    df.to_csv(csv, index=False)
    _, score, top = textml.train_text(csv, "text", "mood")
    assert score > 0.9 and "ਵਧੀਆ" in top["ਚੰਗਾ"]

    model, preds = str(tmp_path / "m.joblib"), str(tmp_path / "p.csv")
    main(["text", csv, "--column", "text", "--target", "mood", "--out", model])
    main(["predict", model, csv, "--out", preds])
    assert (pd.read_csv(preds)["prediction"] == df["mood"]).all()


def test_outliers_finds_the_far_point(tmp_path):
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"a": rng.normal(size=50), "b": rng.normal(size=50)})
    df.loc[7] = [40.0, -40.0]
    csv = str(tmp_path / "d.csv")
    df.to_csv(csv, index=False)
    out = textml.outliers(csv)
    assert out.index[0] == 7 and bool(out.iloc[0]["outlier"])
