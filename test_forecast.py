import numpy as np
import pandas as pd

from mglearn import forecast
from mglearn.cli import main


def test_forecast_follows_a_wave(tmp_path):
    t = np.arange(120)
    csv, out = str(tmp_path / "s.csv"), tmp_path / "f.html"
    pd.DataFrame({"v": np.sin(t / 6) * 10 + 50}).to_csv(csv, index=False)
    _, future, error, naive = forecast.forecast(csv, "v", steps=12)
    assert len(future) == 12 and error < naive
    main(["forecast", csv, "--column", "v", "--out", str(out)])
    assert "<svg" in out.read_text() and (tmp_path / "f.csv").exists()
