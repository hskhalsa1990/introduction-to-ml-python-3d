"""CSV cleaning and a question-and-answer menu for the command line."""
import pandas as pd


def clean_csv(path, keep=None):
    """Return (cleaned DataFrame, list of what changed).

    Trims spaces, drops empty and constant columns, then empty and duplicate rows.
    The column named in `keep` is never dropped. Missing values are left alone,
    because the models fill them without leaking test data.
    """
    df = pd.read_csv(path)
    changes = []
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(lambda v: (v.strip() or None) if isinstance(v, str) else v)
    constant = [c for c in df.columns if c != keep and df[c].nunique(dropna=False) <= 1]
    if constant:
        df = df.drop(columns=constant)
        changes.append(f"dropped constant columns: {', '.join(map(str, constant))}")
    for label, step in (("empty", lambda d: d.dropna(how="all")),
                        ("duplicate", lambda d: d.drop_duplicates())):
        before = len(df)
        df = step(df)
        if len(df) < before:
            changes.append(f"removed {before - len(df)} {label} rows")
    return df, changes


# number: (label, command, questions as (prompt, option); option None = positional)
CHOICES = {
    "1": ("ਕਾਲਮਾਂ ਦੀ ਜਾਂਚ", "inspect", []),
    "2": ("CSV ਸਾਫ਼ ਕਰੋ", "clean", []),
    "3": ("ਮਾਡਲਾਂ ਦੀ ਤੁਲਨਾ", "compare", [("Target ਕਾਲਮ", "--target")]),
    "4": ("HTML ਰਿਪੋਰਟ", "report", [("Target ਕਾਲਮ", "--target")]),
    "5": ("3D ਚਾਰਟ", "plot3d", [("Target ਕਾਲਮ", "--target")]),
    "6": ("ਗਰੁੱਪ ਬਣਾਓ", "cluster", []),
    "7": ("ਅਜੀਬ ਕਤਾਰਾਂ", "outliers", []),
    "8": ("ਭਵਿੱਖਬਾਣੀ", "forecast", [("ਅੰਕੀ ਕਾਲਮ", "--column")]),
    "9": ("ਖਾਲੀ target ਭਰੋ", "fill", [("Target ਕਾਲਮ", "--target")]),
}


def menu(run, ask=input):
    """Ask questions and call run(argv) until the user enters 0."""
    while True:
        print()
        for key, (label, _, _) in CHOICES.items():
            print(f" {key}. {label}")
        print(" 0. ਬਾਹਰ")
        try:
            choice = ask("ਨੰਬਰ: ").strip()
            if choice == "0":
                return
            if choice not in CHOICES:
                continue
            _, command, questions = CHOICES[choice]
            argv = [command, ask("CSV ਫ਼ਾਈਲ: ").strip().strip("'\"")]
            for prompt, option in questions:
                argv += [option, ask(prompt + ": ").strip()]
            run(argv)
        except (EOFError, KeyboardInterrupt):
            return
        except (Exception, SystemExit) as exc:
            print("ਗਲਤੀ:", exc)
