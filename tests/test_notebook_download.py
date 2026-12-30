"""Notebook downloads must preserve the report and its suggested filename."""

import json
import re

import pytest

from quantstats import reports, utils


@pytest.mark.parametrize(
    ("html", "filename"),
    [
        ("<h1>O'Brien  策略</h1>\n<pre>C:\\reports\\today</pre>", 'Q1 "final".html'),
        ('<script type="application/json">{}</script>\n{{filename}}', "report.html"),
    ],
    ids=["quotes-and-whitespace", "custom-template"],
)
def test_notebook_download_preserves_text(monkeypatch, html, filename):
    displayed = []
    monkeypatch.setattr(utils, "_in_notebook", lambda: True)
    monkeypatch.setattr(reports, "iHTML", str, raising=False)
    monkeypatch.setattr(reports, "iDisplay", displayed.append, raising=False)

    reports._download_html(html, filename)

    (script,) = displayed
    assert script.lower().count("</script>") == 1
    blob = re.search(r"new Blob\(\[(.*?)\],", script)
    download = re.search(r"\.download\s*=\s*(.*?);", script)
    assert blob and download
    assert json.loads(download[1]) == filename
    assert json.loads(blob[1]) == html
