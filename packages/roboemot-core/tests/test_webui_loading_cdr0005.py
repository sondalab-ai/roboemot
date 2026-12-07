"""The loading line is ready for the kit's thinking matrix (CDR-0005, issue #329).

The behaviour tests run the served app.js in Node on the small DOM of
``fixtures/loading_cdr0005/page.cjs``: no npm packages, no network. No motion module is loaded.
"""

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
STATIC = TESTS.parent / "src" / "roboemot" / "webui" / "static"
PAGE = TESTS / "fixtures" / "loading_cdr0005" / "page.cjs"
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}


class Tree(HTMLParser):
    """index.html as nested dicts; text (whitespace too) stays as strings."""

    def __init__(self):
        super().__init__()
        self.top = {"tag": "#document", "attrs": [], "children": []}
        self.stack = [self.top]
        self.by_id = {}

    def handle_starttag(self, tag, attrs):
        node = {"tag": tag, "attrs": attrs, "children": []}
        self.stack[-1]["children"].append(node)
        if "id" in dict(attrs):
            self.by_id[dict(attrs)["id"]] = node
        if tag not in VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        if tag not in VOID and len(self.stack) > 1:
            self.stack.pop()

    def handle_data(self, data):
        self.stack[-1]["children"].append(data)


def parsed() -> Tree:
    tree = Tree()
    tree.feed((STATIC / "index.html").read_text(encoding="utf-8"))
    return tree


def play(scenario: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    html = next(c for c in parsed().top["children"] if isinstance(c, dict))
    done = subprocess.run(
        [node, str(PAGE), str(STATIC / "app.js"), scenario],
        input=json.dumps(html),
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    assert seen["errors"] == []
    return seen


def assert_loading(snap: dict) -> None:
    assert snap["hidden"] is False
    assert snap["spans"] == ["Loading..."]
    assert snap["lineBusy"] == "true"
    assert snap["viewBusy"] == "true"


def assert_idle(snap: dict) -> None:
    assert snap["hidden"] is True
    assert snap["text"] == ""
    assert snap["lineBusy"] is None
    assert snap["viewBusy"] is None


def test_the_loading_line_is_a_thinking_line_with_one_span():
    line = parsed().by_id["view-loading"]
    classes = (dict(line["attrs"]).get("class") or "").split()
    assert "sl-thinking" in classes
    assert "hint" not in classes
    assert [c["tag"] for c in line["children"] if isinstance(c, dict)] == ["span"]


def test_a_waiting_tab_shows_the_text_in_the_span_and_both_are_busy():
    assert_loading(play("draws")["during"])


@pytest.mark.parametrize("outcome", ["draws", "fails"])
def test_the_line_is_idle_after_the_view_draws_or_its_request_fails(outcome):
    seen = play(outcome)
    assert_loading(seen["during"])
    assert seen["after"]["drew"] is True
    assert_idle(seen["after"])


def test_another_child_of_the_line_survives_and_the_span_is_the_same_node():
    seen = play("child")
    assert seen["hadSpan"] is True
    assert_loading(seen["during"])
    assert_idle(seen["after"])
    assert seen["extraKept"] is True
    assert seen["sameSpan"] is True


def test_a_tab_that_draws_at_once_never_shows_or_busies_the_line():
    seen = play("immediate")
    for snap in (seen["during"], seen["after"]):
        assert_idle(snap)
    shown = [w for w in seen["log"] if w == ["hidden", None]]
    busied = [w for w in seen["log"] if w[0] == "aria-busy" and w[1] is not None]
    assert shown == []
    assert busied == []
    # The same page does show and busy the line for a tab that waits.
    assert_loading(seen["waiting"])


def test_an_earlier_answer_leaves_the_later_tab_loading_and_busy():
    assert_loading(play("overtaken")["after"])


def test_without_the_motion_module_the_text_shows_and_hides_with_no_error():
    seen = play("draws")  # play() asserts there was no script error
    assert seen["motion"] == "undefined"
    assert seen["during"]["hidden"] is False
    assert seen["during"]["spans"] == ["Loading..."]
    assert seen["after"]["hidden"] is True
    assert seen["after"]["text"] == ""
