from mglearn import webapp


def test_every_task_returns_a_page():
    data = ("a,b,label\n" + "".join(f"{i * .5},{(i * 7) % 11 + .5},{'<y>' if i > 20 else 'n'}\n"
                                    for i in range(40))).encode()
    for task in ("report", "plot3d", "inspect", "compare", "cluster", "outliers"):
        assert "<" in webapp.run_task(task, "label", data)
    assert "<svg" in webapp.run_task("forecast", "a", data)
