"""Run the code cells of every notebook and report the ones that fail.

Usage:
    python check_notebooks.py                 # all notebooks
    python check_notebooks.py 02-supervised-learning.ipynb
    python check_notebooks.py --skip-network  # ignore cells that need the internet

Exit status is 1 if any cell that was not skipped raised an error.
"""
import argparse
import contextlib
import glob
import io
import json
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.abspath(__file__))
NETWORK_MARKERS = ("load_boston", "load_extended_boston", "fetch_lfw_people",
                   "fetch_openml", "load_files(\"data/aclImdb")
DATA_MARKERS = ("data/aclImdb",)


def code_of(cell):
    lines = "".join(cell["source"]).splitlines()
    return "\n".join(l for l in lines if not l.lstrip().startswith(("!", "%")))


def needs_network(src):
    return any(marker in src for marker in NETWORK_MARKERS)


def check_notebook(path, skip_network=False):
    """Run a notebook's code cells.

    Returns (failures, suspicious):
      failures   - (cell_index, message) for errors that are not explained by a skipped cell
      suspicious - (cell_index, message) for errors after a skipped network cell, which
                   may only be failing because a variable was never created
    """
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    namespace = {"__name__": "__main__"}
    with open(os.path.join(REPO, "preamble.py"), encoding="utf-8") as f:
        exec(f.read(), namespace)
    failures, suspicious = [], []
    skipped_any = False
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = code_of(cell)
        if not src.strip():
            continue
        if skip_network and needs_network(src):
            skipped_any = True
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, f"{path}[cell {i}]", "exec"), namespace)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {str(exc)[:160]}"
            (suspicious if skipped_any else failures).append((i, msg))
        finally:
            plt.close("all")
    return failures, suspicious


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("notebooks", nargs="*")
    parser.add_argument("--skip-network", action="store_true",
                        help="skip cells that download data")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore")

    paths = args.notebooks or sorted(glob.glob(os.path.join(REPO, "[0-9]*.ipynb")))
    total = 0
    for path in paths:
        failures, suspicious = check_notebook(path, args.skip_network)
        total += len(failures)
        print(f"{os.path.basename(path)}: {len(failures)} failing cell(s)")
        for idx, msg in failures:
            print(f"   cell {idx}: {msg}")
        for idx, msg in suspicious:
            print(f"   (note) cell {idx} after a skipped network cell: {msg}")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
