"""Smoke tests for the mglearn helper library.

Run with:  pytest -q
These use a non-interactive matplotlib backend so they also run on CI.
"""
import glob
import importlib
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import mglearn  # noqa: E402
from mglearn import datasets  # noqa: E402

# Functions that need the network (or are slow) are skipped on failure.
NETWORK_FUNCS = {"load_boston", "load_extended_boston"}


def test_package_imports():
    assert mglearn.__version__


@pytest.mark.parametrize("func, shape", [
    (datasets.make_forge, (26, 2)),
    (datasets.make_wave, (100, 1)),
])
def test_synthetic_datasets_have_expected_shape(func, shape):
    X, y = func()
    assert X.shape == shape
    assert len(y) == shape[0]


def test_make_signals_returns_three_nonnegative_columns():
    S = datasets.make_signals()
    assert S.shape == (2000, 3)
    assert S.min() >= 0


def test_citibike_loads_and_is_resampled_to_three_hours():
    series = datasets.load_citibike()
    assert len(series) > 0
    assert series.index.to_series().diff().dropna().eq(
        np.timedelta64(3, "h")).all()


def test_load_boston_from_openml():
    try:
        X, y = datasets.load_boston().data, datasets.load_boston().target
    except Exception as exc:  # no network, OpenML down, etc.
        pytest.skip(f"OpenML not reachable: {exc!r}")
    assert X.shape == (506, 13)
    assert y.shape == (506,)


def _drawable_cases():
    from mglearn.cli import drawable_functions, figure_names
    cases = []
    for name in figure_names():
        for fname, _ in drawable_functions(name):
            cases.append((name, fname))
    return cases


@pytest.mark.parametrize("module_name, func_name", _drawable_cases())
def test_plot_function_draws_headless(module_name, func_name):
    """Every plot_* function that needs no arguments must draw without raising."""
    from mglearn.cli import drawable_functions
    fn = dict(drawable_functions(module_name))[func_name]
    try:
        fn()
    except ModuleNotFoundError as exc:  # optional extra such as ipywidgets not installed
        pytest.skip(f"optional package missing: {exc}")
    except OSError as exc:  # e.g. the function downloads data and there is no network
        if "urlopen" in str(exc) or "Name or service" in str(exc):
            pytest.skip(f"needs network: {exc!r}")
        raise
    finally:
        plt.close("all")


def test_cli_lists_known_figures():
    from mglearn.cli import figure_names
    names = figure_names()
    assert "plot_pca" in names
    assert all(not n.endswith(".py") for n in names)


def test_cli_draw_writes_png_files():
    import tempfile
    from mglearn.cli import draw_figure
    with tempfile.TemporaryDirectory() as out:
        paths = draw_figure("plot_pca", out)
        assert paths
        assert all(os.path.getsize(p) > 0 for p in paths)


def test_cli_rejects_unknown_figure():
    from mglearn.cli import draw_figure
    with pytest.raises(SystemExit):
        draw_figure("plot_does_not_exist")


def test_train_on_csv_classification_and_regression():
    import os
    import tempfile
    import pandas as pd
    from mglearn.cli import train_on_csv
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)})
    df["label"] = np.where(df.a + df.b > 0, "yes", "no")
    df["value"] = 2 * df.a + df.b
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "data.csv")
        df.to_csv(path, index=False)
        _, acc, kind = train_on_csv(path, "label", "logreg", cv=3)
        assert kind == "classification" and acc > 0.8
        model_path = os.path.join(d, "m.joblib")
        _, r2, kind = train_on_csv(path, "value", "logreg", cv=3, out=model_path)
        assert kind == "regression" and r2 > 0.9
        assert os.path.exists(model_path)

