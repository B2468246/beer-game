"""The page: one vocabulary, calm wording, and a label for every field."""

import re
from html.parser import HTMLParser
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "static"
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]")


def static_texts() -> dict[str, str]:
    return {str(path.relative_to(STATIC)): path.read_text(encoding="utf-8")
            for path in STATIC.rglob("*") if path.suffix in {".html", ".js", ".css", ".svg"}}


class Fields(HTMLParser):
    """The form fields of a page, and which of them have a label."""

    def __init__(self):
        super().__init__()
        self.fields, self.labelled, self.label_depth = [], set(), 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "label":
            self.label_depth += 1
            if attrs.get("for"):
                self.labelled.add(attrs["for"])
        if tag in {"input", "select", "textarea"} and attrs.get("type") != "hidden":
            name = attrs.get("id") or repr(attrs)
            self.fields.append(name)
            if self.label_depth or attrs.get("aria-label") or attrs.get("aria-labelledby"):
                self.labelled.add(name)

    def handle_endtag(self, tag):
        if tag == "label":
            self.label_depth -= 1


def test_no_emoji_in_the_interface():
    for name, text in static_texts().items():
        assert not EMOJI.search(text), name


def test_one_vocabulary_in_the_interface():
    for name, text in static_texts().items():
        for word in ["Professor", "Kick", "Manufacturer", "Brewery", "EUR", "Rename"]:
            assert word not in text, (name, word)


def test_every_field_on_the_page_has_a_label():
    page = Fields()
    page.feed((STATIC / "index.html").read_text(encoding="utf-8"))
    assert page.fields
    assert [field for field in page.fields if field not in page.labelled] == []
