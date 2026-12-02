from table_query import apply_query


def test_list_filter_means_in():
    rows = [{"status": "a"}, {"status": "b"}, {"status": "c"}]
    assert apply_query(rows, filters={"status": ["a", "c"]}) == [
        {"status": "a"},
        {"status": "c"},
    ]


def test_nulls_sort_last_ascending():
    rows = [{"score": 2}, {"score": None}, {}, {"score": 1}]
    assert apply_query(rows, order_by=("score", False)) == [
        {"score": 1},
        {"score": 2},
        {"score": None},
        {},
    ]


def test_nulls_sort_last_descending():
    rows = [{"score": 2}, {"score": None}, {}, {"score": 5}]
    assert apply_query(rows, order_by=("score", True)) == [
        {"score": 5},
        {"score": 2},
        {"score": None},
        {},
    ]


def test_none_filter_matches_missing_and_null():
    rows = [{"id": 1, "tag": None}, {"id": 2}, {"id": 3, "tag": "x"}]
    assert apply_query(rows, filters={"tag": None}) == [{"id": 1, "tag": None}, {"id": 2}]
    assert apply_query(rows, filters={"tag": [None, "x"]}) == [
        {"id": 1, "tag": None},
        {"id": 2},
        {"id": 3, "tag": "x"},
    ]
