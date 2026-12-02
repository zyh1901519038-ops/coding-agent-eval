"""Tiny template renderer used by notification emails."""


def render_template(template, context):
    return _render(template, dict(context))


def _render(template, scope):
    output = []
    index = 0
    while index < len(template):
        if template.startswith("{% for ", index):
            header_end = template.find("%}", index)
            if header_end < 0:
                raise ValueError("unclosed for header")
            header = template[index + 7 : header_end].strip()
            variable, _, expression = header.partition(" in ")
            variable = variable.strip()
            expression = expression.strip()
            if not variable or not expression:
                raise ValueError("malformed for header")
            body_end = _find_block_end(template, header_end + 2)
            body = template[header_end + 2 : body_end]
            if expression not in scope:
                raise KeyError(expression)
            for value in scope[expression]:
                inner_scope = dict(scope)
                inner_scope[variable] = value
                output.append(_render(body, inner_scope))
            index = body_end + len("{% endfor %}")
        elif template.startswith("{{", index):
            end = template.find("}}", index)
            if end < 0:
                raise ValueError("unclosed expression")
            name = template[index + 2 : end].strip()
            if name not in scope:
                raise KeyError(name)
            output.append(str(scope[name]))
            index = end + 2
        else:
            output.append(template[index])
            index += 1
    return "".join(output)


def _find_block_end(template, start):
    depth = 1
    cursor = start
    while depth > 0:
        next_for = template.find("{% for ", cursor)
        next_end = template.find("{% endfor %}", cursor)
        if next_end < 0:
            raise ValueError("unclosed for block")
        if 0 <= next_for < next_end:
            depth += 1
            cursor = next_for + 7
        else:
            depth -= 1
            if depth == 0:
                return next_end
            cursor = next_end + len("{% endfor %}")
    raise ValueError("unclosed for block")
