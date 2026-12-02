"""Parse simple Markdown tables."""


def split_row(line):
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|") and not text.endswith("\\|"):
        text = text[:-1]
    cells = []
    buffer = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] == "|":
            buffer.append("|")
            index += 2
        elif char == "|":
            cells.append("".join(buffer).strip())
            buffer = []
            index += 1
        else:
            buffer.append(char)
            index += 1
    cells.append("".join(buffer).strip())
    return cells


def parse_markdown_table(lines):
    if len(lines) < 2:
        raise ValueError("a Markdown table needs a header and a separator row")
    header = split_row(lines[0])
    rows = []
    for line in lines[2:]:
        cells = split_row(line)
        cells = (cells + [""] * len(header))[: len(header)]
        rows.append(cells)
    return header, rows
