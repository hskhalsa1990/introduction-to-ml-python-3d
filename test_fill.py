import pandas as pd

from mglearn import automl, webapp
from mglearn.cli import main


def test_fill_text_and_number_targets(tmp_path):
    a = list(range(40))
    df = pd.DataFrame({"a": a, "label": ["low" if i < 20 else "high" for i in a],
                       "value": [2.0 * i for i in a]})
    df.loc[[3, 33], ["label", "value"]] = None
    csv = str(tmp_path / "d.csv")

    df[["a", "label"]].to_csv(csv, index=False)
    out, _, score, base = automl.fill_missing_target(csv, "label")
    assert list(out.loc[[3, 33], "label"]) == ["low", "high"] and score > base
    assert "filled.csv" in webapp.run_task("fill", "label", open(csv, "rb").read())

    df[["a", "value"]].to_csv(csv, index=False)
    main(["fill", csv, "--target", "value", "--out", str(tmp_path / "f.csv")])
    assert pd.read_csv(tmp_path / "f.csv")["value"].notna().all()
