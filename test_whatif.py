from mglearn import webapp


def test_whatif_predicts_one_row():
    data = ("size,city,label\n" + "".join(f"{i},{'a' if i % 2 else 'b'},{'big' if i > 20 else 'small'}\n"
                                          for i in range(40))).encode()
    assert 'name="f1"' in webapp.run_task("whatif", "label", data)
    assert webapp.predict_one("f0=38&f1=a") .startswith("label: big")
    assert webapp.predict_one("f0=2&f1=") .startswith("label: small")
