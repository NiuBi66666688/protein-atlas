from proteinatlas.buckets import bucket_of, length_bucket, order_bucket, parse_mutant, position_bucket


def test_parse_single():
    assert parse_mutant("A123G") == [("A", 123, "G")]


def test_parse_multi():
    assert parse_mutant("A1G:B2C") == [("A", 1, "G"), ("B", 2, "C")]


def test_parse_bad():
    assert parse_mutant("A123") is None
    assert parse_mutant("") is None


def test_order_bucket_edges():
    assert order_bucket("A1G") == "1"
    assert order_bucket("A1G:B2C") == "2"
    assert order_bucket(":".join(["A1G"] * 5)) == "3-5"
    assert order_bucket(":".join(["A1G"] * 6)) == "6+"


def test_length_bucket_edges():
    assert length_bucket(200) == "S"
    assert length_bucket(201) == "M"
    assert length_bucket(700) == "L"
    assert length_bucket(701) == "XL"


def test_position_bucket():
    assert position_bucket("A1G", 300) == "N"
    assert position_bucket("A150G", 300) == "mid"
    assert position_bucket("A299G", 300) == "C"


def test_bucket_of_shape():
    assert set(bucket_of(393, "A1G")) == {"length", "order", "position"}
