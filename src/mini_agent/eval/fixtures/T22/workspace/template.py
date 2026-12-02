"""Tiny template renderer used by notification emails."""


def render_template(template, context):
    scope = dict(context)
    return _render(template, scope)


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
            end = template.find("{% endfor %}", header_end + 2)
            if end < 0:
                raise ValueError("unclosed for block")
            body = template[header_end + 2 : end]
            for value in scope[expression]:
                scope[variable] = value
                output.append(_render(body, scope))
            index = end + len("{% endfor %}")
        elif template.startswith("{{", index):
            end = template.find("}}", index)
            if end < 0:
                raise ValueError("unclosed expression")
            name = template[index + 2 : end].strip()
            output.append(str(scope[name]))
            index = end + 2
        else:
            output.append(template[index])
            index += 1
    return "".join(output)
