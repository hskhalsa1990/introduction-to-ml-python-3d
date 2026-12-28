import pandas as pd
from sklearn.datasets import make_classification

from mglearn.cli import main


def test_plot3d_writes_offline_page(tmp_path):
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    df = pd.DataFrame(X, columns=["</script>", "b", "c", "d"])
    df["label"] = y
    csv, out = str(tmp_path / "d.csv"), tmp_path / "c.html"
    df.to_csv(csv, index=False)
    main(["plot3d", csv, "--target", "label", "--out", str(out)])
    page = out.read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and "http" not in page
    assert all(t in page for t in ('"scatter"', '"surface"', '"bars"'))


def test_plot3d_adds_correlation_surface():
    from mglearn import plot3d
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    plots = plot3d.make_plots(pd.DataFrame(X, columns=list("abcd")), y)
    grid = next(p for p in plots if p["title"] == "3D correlation")["grid"]
    assert len(grid) == 4 and abs(grid[0][0] - 1) < 1e-9
    assert any("k-Means" in p["title"] for p in plots)
