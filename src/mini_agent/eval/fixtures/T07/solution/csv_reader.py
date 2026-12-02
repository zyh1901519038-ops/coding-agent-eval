"""Parse one CSV record without external dependencies."""


def parse_csv_line(line):
    if "\n" in line or "\r" in line:
        raise ValueError("parse_csv_line expects exactly one record")
    fields = []
    buffer = []
    in_quotes = False
    index = 0
    while index < len(line):
        char = line[index]
        if in_quotes:
            if char == '"':
                if index + 1 < len(line) and line[index + 1] == '"':
                    buffer.append('"')
                    index += 2
                else:
                    in_quotes = False
                    index += 1
            else:
                buffer.append(char)
                index += 1
        else:
            if char == '"':
                if buffer:
                    raise ValueError("quotes must start a field")
                in_quotes = True
                index += 1
            elif char == ",":
                fields.append("".join(buffer))
                buffer = []
                index += 1
            else:
                buffer.append(char)
                index += 1
    if in_quotes:
        raise ValueError("unterminated quoted field")
    fields.append("".join(buffer))
    return fields
