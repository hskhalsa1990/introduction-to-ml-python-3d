"""Command-line helpers for the book's code.

Examples::

    python mg_cli.py list-figures          # names of every plot_*.py figure
    python mg_cli.py draw plot_pca         # draw one figure (saves PNGs to ./figures)
    python mg_cli.py datasets              # shapes of the offline datasets
"""
import argparse
import glob
import importlib
import inspect
import os
import sys

import matplotlib

FIGURE_DIR = "figures"
MODEL_NAMES = ["knn", "logreg", "tree", "forest", "boost", "svm"]


def figure_names():
    here = os.path.dirname(os.path.abspath(__file__))
    return sorted(os.path.splitext(os.path.basename(f))[0][3:]
                  for f in glob.glob(os.path.join(here, "mg_plot_*.py")))


def _module(name):
    # Re-import so a module that was loaded earlier is still importable as usual.
    return importlib.import_module("mglearn." + name)


def drawable_functions(name):
    """Return [(function_name, function)] for the plot_* functions in a figure module
    that can be called without arguments. The others need data from the notebooks."""
    module = _module(name)
    found = []
    for fname, fn in inspect.getmembers(module, inspect.isfunction):
        if not fname.startswith("plot_") or fn.__module__ != module.__name__:
            continue
        required = [p for p in inspect.signature(fn).parameters.values()
                    if p.default is inspect._empty]
        if not required:
            found.append((fname, fn))
    return found


def draw_figure(name, out_dir=FIGURE_DIR):
    """Draw every no-argument figure in a plot_*.py module and save it as PNG."""
    if name not in figure_names():
        raise SystemExit(f"Unknown figure '{name}'. Run 'list-figures' to see the names.")
    functions = drawable_functions(name)
    if not functions:
        raise SystemExit(f"'{name}' only has functions that need data; see its notebook.")
    import matplotlib.pyplot as plt
    matplotlib.use("Agg")
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fname, fn in functions:
        plt.close("all")
        fn()
        for i, num in enumerate(plt.get_fignums()):
            path = os.path.join(out_dir, f"{fname}_{i}.png")
            plt.figure(num).savefig(path)
            paths.append(path)
    plt.close("all")
    return paths


def train_on_csv(csv_path, target, model="forest", cv=5, out=None):
    """Train a model on your own CSV and return (pipeline, mean_cv_score, kind).

    Missing values are filled, numbers are scaled and text is one-hot encoded.
    """
    from mglearn import automl
    X, y = automl.load_csv(csv_path, target)
    pipe, score, kind = automl.fit_model(X, y, model, cv)
    if out:
        import joblib
        joblib.dump({"model": pipe, "features": list(X.columns), "target": target}, out)
    return pipe, score, kind


def dataset_summary():
    """Return {name: shape} for the datasets that work without the network."""
    from mglearn import datasets
    summary = {}
    X, y = datasets.make_forge()
    summary["make_forge"] = (X.shape, y.shape)
    X, y = datasets.make_wave()
    summary["make_wave"] = (X.shape, y.shape)
    summary["make_signals"] = datasets.make_signals().shape
    summary["load_citibike"] = (len(datasets.load_citibike()),)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mglearn", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-figures", help="list the figures that can be drawn")
    draw = sub.add_parser("draw", help="draw one figure and save it as PNG")
    draw.add_argument("name")
    draw.add_argument("--out", default=FIGURE_DIR, help="output folder")
    sub.add_parser("datasets", help="show the shapes of the offline datasets")
    train = sub.add_parser("train", help="train a model on your own CSV file")
    train.add_argument("csv", help="path to a CSV file with a header row")
    train.add_argument("--target", required=True, help="name of the column to predict")
    train.add_argument("--model", default="forest", choices=MODEL_NAMES)
    train.add_argument("--cv", type=int, default=5, help="number of cross-validation folds")
    train.add_argument("--out", help="save the trained model to this .joblib file")
    comp = sub.add_parser("compare", help="rank all models on your CSV")
    comp.add_argument("csv")
    comp.add_argument("--target", required=True)
    comp.add_argument("--cv", type=int, default=5)
    rep = sub.add_parser("report", help="write an HTML report for your CSV")
    rep.add_argument("csv")
    rep.add_argument("--target", required=True)
    rep.add_argument("--cv", type=int, default=5)
    rep.add_argument("--out", default="report.html")
    pred = sub.add_parser("predict", help="predict with a saved model")
    pred.add_argument("model", help=".joblib file that you saved with train --out")
    pred.add_argument("csv")
    pred.add_argument("--out", default="predictions.csv")
    insp = sub.add_parser("inspect", help="check the columns of your CSV")
    insp.add_argument("csv")
    tun = sub.add_parser("tune", help="search for better model settings")
    tun.add_argument("csv")
    tun.add_argument("--target", required=True)
    tun.add_argument("--model", default="forest", choices=MODEL_NAMES)
    tun.add_argument("--cv", type=int, default=5)
    tun.add_argument("--out", help="save the best model to this .joblib file")
    clus = sub.add_parser("cluster", help="group similar rows (no target needed)")
    clus.add_argument("csv")
    clus.add_argument("--k", type=int, help="number of groups (default: choose automatically)")
    clus.add_argument("--out", default="clusters.csv")
    txt = sub.add_parser("text", help="train a text classifier")
    txt.add_argument("csv")
    txt.add_argument("--column", required=True, help="column that holds the text")
    txt.add_argument("--target", required=True)
    txt.add_argument("--out", help="save the model to this .joblib file")
    odd = sub.add_parser("outliers", help="find unusual rows")
    odd.add_argument("csv")
    odd.add_argument("--fraction", type=float, default=0.05)
    odd.add_argument("--out", default="outliers.csv")
    p3d = sub.add_parser("plot3d", help="rotatable 3D charts for your CSV")
    p3d.add_argument("csv")
    p3d.add_argument("--target", required=True)
    p3d.add_argument("--out", default="chart3d.html")
    fc = sub.add_parser("forecast", help="predict the next values of a column")
    fc.add_argument("csv")
    fc.add_argument("--column", required=True)
    fc.add_argument("--date", help="column to sort by")
    fc.add_argument("--steps", type=int, default=10)
    fc.add_argument("--lags", type=int, default=12)
    fc.add_argument("--out", default="forecast.html", help="chart; a .csv is written next to it")
    cl = sub.add_parser("clean", help="remove duplicates and useless columns")
    cl.add_argument("csv")
    cl.add_argument("--keep", help="column that must not be dropped")
    cl.add_argument("--out", default="cleaned.csv")
    sub.add_parser("menu", help="question-and-answer menu")
    web = sub.add_parser("serve", help="local web app for your browser")
    web.add_argument("--port", type=int, default=8000)
    fill = sub.add_parser("fill", help="predict the empty cells of the target column")
    fill.add_argument("csv")
    fill.add_argument("--target", required=True)
    fill.add_argument("--out", default="filled.csv")
    args = parser.parse_args(argv)

    if args.command == "list-figures":
        print("\n".join(figure_names()))
    elif args.command == "draw":
        for path in draw_figure(args.name, args.out):
            print(path)
    elif args.command == "train":
        _, score, kind = train_on_csv(args.csv, args.target, args.model, args.cv, args.out)
        metric = "accuracy" if kind == "classification" else "R^2"
        print(f"{kind} with {args.model}: mean cross-validation {metric} = {score:.3f}")
        if args.out:
            print(f"saved model to {args.out}")
    elif args.command == "compare":
        from mglearn import automl
        kind, rows = automl.compare(*automl.load_csv(args.csv, args.target), cv=args.cv)
        print(kind, "(accuracy)" if kind == "classification" else "(R^2)")
        for name, mean, std in rows:
            print(f"{name:10s} {mean:7.3f} +/- {std:.3f}")
    elif args.command == "report":
        from mglearn import automl
        import matplotlib
        matplotlib.use("Agg")
        best = automl.write_report(args.csv, args.target, args.out, args.cv)
        print(f"best model: {best}; report saved to {args.out}")
    elif args.command == "predict":
        from mglearn import automl
        automl.predict_csv(args.model, args.csv).to_csv(args.out, index=False)
        print(f"saved {args.out}")
    elif args.command == "inspect":
        from mglearn import explore
        print(explore.inspect_csv(args.csv).to_string(index=False))
    elif args.command == "tune":
        from mglearn import automl, explore
        X, y = automl.load_csv(args.csv, args.target)
        model, score, params = explore.tune(X, y, args.model, args.cv)
        print(f"best CV score = {score:.3f} with {params}")
        if args.out:
            import joblib
            joblib.dump({"model": model, "features": list(X.columns), "target": args.target}, args.out)
            print(f"saved model to {args.out}")
    elif args.command == "cluster":
        from mglearn import explore
        out, k, score = explore.cluster(args.csv, args.k)
        out.to_csv(args.out, index=False)
        print(f"{k} clusters, silhouette = {score:.3f}; saved {args.out}")
        print(out["cluster"].value_counts().sort_index().to_string())
    elif args.command == "text":
        from mglearn import textml
        model, score, top = textml.train_text(args.csv, args.column, args.target)
        print(f"mean cross-validation accuracy = {score:.3f}")
        for label, words in top.items():
            print(f"{label}: {', '.join(words)}")
        if args.out:
            import joblib
            joblib.dump({"model": model, "features": [args.column], "target": args.target}, args.out)
            print(f"saved model to {args.out}")
    elif args.command == "outliers":
        from mglearn import textml
        out = textml.outliers(args.csv, args.fraction)
        out.to_csv(args.out, index=False)
        print(f"{int(out['outlier'].sum())} unusual rows; saved {args.out}")
    elif args.command == "plot3d":
        from mglearn import automl, plot3d
        plot3d.render(plot3d.make_plots(*automl.load_csv(args.csv, args.target)), args.out)
        print(f"saved {args.out}")
    elif args.command == "forecast":
        from pathlib import Path
        import pandas as pd
        from mglearn import forecast as fc_module
        history, future, error, naive = fc_module.forecast(
            args.csv, args.column, args.steps, args.lags, args.date)
        fc_module.chart(history, future, args.out)
        pd.DataFrame({"step": range(1, len(future) + 1), args.column: future}).to_csv(
            Path(args.out).with_suffix(".csv"), index=False)
        print(f"test error = {error:.4g} (naive = {naive:.4g}); saved {args.out}")
        if error >= naive:
            print("Warning: not better than repeating the last value. Do not rely on it.")
    elif args.command == "clean":
        from mglearn import easy
        df, changes = easy.clean_csv(args.csv, args.keep)
        df.to_csv(args.out, index=False)
        print("\n".join(changes) or "nothing to remove")
        print(f"saved {args.out}")
    elif args.command == "menu":
        from mglearn import easy
        easy.menu(main)
    elif args.command == "serve":
        from mglearn import webapp
        webapp.serve(args.port)
    elif args.command == "fill":
        from mglearn import automl
        out, model, score, base = automl.fill_missing_target(args.csv, args.target)
        out.to_csv(args.out, index=False)
        print(f"{model}: CV score {score:.3f} (baseline {base:.3f}); saved {args.out}")
        if not score > base:
            print("Warning: no better than the baseline. Do not rely on these values.")
    elif args.command == "datasets":
        for name, shape in dataset_summary().items():
            print(f"{name:16s} {shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
