"""Parse one CSV record without external dependencies."""


def parse_csv_line(line):
    return line.split(",")
