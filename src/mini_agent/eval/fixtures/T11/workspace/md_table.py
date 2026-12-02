"""Parse simple Markdown tables."""


def split_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_markdown_table(lines):
    rows = [split_row(line) for line in lines]
    return rows[0], rows[2:]
