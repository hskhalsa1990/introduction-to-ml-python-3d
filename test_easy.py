from mglearn import easy
from mglearn.cli import main


def test_clean_and_menu(tmp_path, capsys=None):
    csv = tmp_path / "d.csv"
    csv.write_text("a,b,same\n1, x ,7\n1,x,7\n2,y,7\n", encoding="utf-8")
    df, changes = easy.clean_csv(str(csv))
    assert list(df.columns) == ["a", "b"] and len(df) == 2 and len(changes) == 2

    answers = iter(["1", "missing.csv", "1", str(csv), "0"])
    seen = []

    def run(argv):
        seen.append(argv)
        main(argv)

    easy.menu(run, ask=lambda _: next(answers))
    assert len(seen) == 2
