from cart import Cart


def test_total():
    c = Cart()
    c.add("apple", 2)
    c.add("milk")
    assert c.total() == 264


def test_add_twice():
    c = Cart()
    c.add("apple")
    c.add("apple")
    assert c.items == {"apple": 2}


def test_remove_last():
    c = Cart()
    c.add("bread")
    c.remove("bread")
    assert c.items == {}


if __name__ == "__main__":
    failed = 0
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
                print("ok    ", name)
            except Exception as e:
                failed += 1
                print("FAILED", name, repr(e))
    raise SystemExit(failed)
