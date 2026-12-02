
from template import render_template


def test_nested_loops_render_every_cell():
    template = (
        "{% for row in rows %}{% for cell in row %}{{ cell }};{% endfor %}|"
        "{% endfor %}"
    )
    assert render_template(template, {"rows": [[1, 2], [3]]}) == "1;2;|3;|"


def test_nested_loop_can_see_outer_variable():
    template = (
        "{% for row in rows %}{% for cell in row %}{{ row }}{{ cell }};"
        "{% endfor %}{% endfor %}"
    )
    assert render_template(template, {"rows": [[1], [2]]}) == "[1]1;[2]2;"


def test_loop_variable_is_restored_after_the_loop():
    template = "{% for x in inner %}{{ x }}{% endfor %}-{{ x }}"
    assert render_template(template, {"x": "outer", "inner": [1, 2]}) == "12-outer"


def test_inner_loop_variable_does_not_clobber_outer_loop_variable():
    template = (
        "{% for x in outer %}{% for y in inner %}{{ y }}{% endfor %}{{ x }};"
        "{% endfor %}"
    )
    assert render_template(template, {"outer": ["a", "b"], "inner": [1, 2]}) == "12a;12b;"
