from md_table import parse_markdown_table, split_row


def test_escaped_pipe_is_literal_text():
    assert split_row("| a \\| b | c |") == ["a | b", "c"]


def test_short_rows_are_padded_to_header_width():
    header, rows = parse_markdown_table(["| name | value |", "| --- | --- |", "| only |"])
    assert header == ["name", "value"]
    assert rows == [["only", ""]]


def test_escaped_pipe_with_empty_cell():
    assert split_row("| a |  | c \\| d |") == ["a", "", "c | d"]


def test_no_outer_pipes_with_escape():
    assert split_row("a \\| b | c") == ["a | b", "c"]
