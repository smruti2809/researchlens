"""The web app page is served with a strict content-security policy."""
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_web_app_is_served_with_strict_policy():
    r = client.get("/")
    assert r.status_code == 200 and "ResearchLens" in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert client.get("/static/app.js").status_code == 200


def test_docs_keep_working_without_the_page_policy():
    r = client.get("/docs")
    assert r.status_code == 200
    assert "content-security-policy" not in r.headers


def test_page_never_inserts_paper_text_as_html():
    js = client.get("/static/app.js").text
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "eval(" not in js


def test_csv_export_guards_against_formula_injection():
    js = client.get("/static/app.js").text
    assert "function downloadCsv" in js and "^[=+\\-@\\t\\r]" in js
