"""[Member 1] Upload hardening, authentication, isolation, deletion, rate limits."""
from __future__ import annotations

from services import audit
from tests.conftest import make_pdf, register_and_login


def upload(client, headers, data: bytes, name="paper.pdf"):
    return client.post("/upload", headers=headers, files={"file": (name, data, "application/pdf")})


# --- Authentication ---------------------------------------------------------

def test_endpoints_require_login(client):
    for method, path in [("get", "/papers"), ("post", "/search"), ("post", "/query"), ("get", "/gaps")]:
        assert getattr(client, method)(path).status_code == 401


def test_bad_token_rejected(client):
    r = client.get("/papers", headers={"Authorization": "Bearer not-a-real-token"})
    assert r.status_code == 401


def test_wrong_password_and_unknown_user_get_same_answer(client):
    register_and_login(client)
    wrong = client.post("/auth/login", data={"username": "alice", "password": "wrong-password"})
    unknown = client.post("/auth/login", data={"username": "nobody", "password": "wrong-password"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_weak_password_and_duplicate_user_rejected(client):
    assert client.post("/auth/register", json={"username": "bob", "password": "short"}).status_code == 422
    register_and_login(client, "bob")
    r = client.post("/auth/register", json={"username": "BOB", "password": "another-pass-1"})
    assert r.status_code == 400


def test_passwords_are_hashed_on_disk(client):
    register_and_login(client, "carol", "plain-text-secret-9")
    from services import settings

    stored = (settings.storage_dir() / "users.json").read_text()
    assert "plain-text-secret-9" not in stored
    assert "pbkdf2_sha256$" in stored


# --- Upload hardening --------------------------------------------------------

def test_valid_pdf_upload(client, paper_pdf):
    headers = register_and_login(client)
    r = upload(client, headers, paper_pdf)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["processing"]["pages"] >= 1
    assert "CNN" in body["structured_fields"]["methods"]


def test_renamed_non_pdf_rejected(client):
    headers = register_and_login(client)
    r = upload(client, headers, b"MZ\x90\x00 this is really an executable", "evil.pdf")
    assert r.status_code == 400
    assert "signature" in r.json()["detail"]


def test_wrong_extension_rejected(client, paper_pdf):
    headers = register_and_login(client)
    assert upload(client, headers, paper_pdf, "paper.exe").status_code == 400


def test_empty_file_rejected(client):
    headers = register_and_login(client)
    assert upload(client, headers, b"").status_code == 400


def test_oversized_file_rejected(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    headers = register_and_login(client)
    data = b"%PDF-1.7\n" + b"0" * (1024 * 1024 + 10)
    assert upload(client, headers, data).status_code == 413


def test_corrupt_pdf_rejected(client):
    headers = register_and_login(client)
    r = upload(client, headers, b"%PDF-1.7\nthis is not a real pdf body")
    assert r.status_code == 400


def test_page_limit(client, monkeypatch):
    monkeypatch.setenv("MAX_PDF_PAGES", "1")
    headers = register_and_login(client)
    data = make_pdf(["page text " * 200] * 12)  # several pages
    assert upload(client, headers, data).status_code == 413


def test_path_in_filename_is_stripped(client, paper_pdf):
    headers = register_and_login(client)
    r = upload(client, headers, paper_pdf, "../../etc/passwd.pdf")
    assert r.status_code == 200
    assert r.json()["filename"] == "passwd.pdf"


# --- Per-user isolation -------------------------------------------------------

def test_users_cannot_see_each_others_papers(client, paper_pdf):
    alice = register_and_login(client, "alice")
    bob = register_and_login(client, "bob")
    paper_id = upload(client, alice, paper_pdf).json()["paper_id"]

    assert paper_id in client.get("/papers", headers=alice).json()
    assert client.get("/papers", headers=bob).json() == {}
    assert client.get(f"/papers/{paper_id}", headers=bob).status_code == 404
    assert client.post("/search", headers=bob, json={"query": "accuracy", "paper_ids": [paper_id]}).status_code == 404
    assert client.post("/query", headers=bob, json={"question": "what accuracy?", "paper_ids": [paper_id]}).status_code == 404
    assert client.delete(f"/papers/{paper_id}", headers=bob).status_code == 404
    # Bob's default search covers only his own (zero) papers.
    assert client.post("/search", headers=bob, json={"query": "accuracy"}).status_code == 404


def test_get_paper_bug_fixed(client, paper_pdf):
    headers = register_and_login(client)
    paper_id = upload(client, headers, paper_pdf).json()["paper_id"]
    r = client.get(f"/papers/{paper_id}", headers=headers)
    assert r.status_code == 200
    assert r.json()["paper_id"] == paper_id


# --- Deletion and audit log ---------------------------------------------------

def test_delete_removes_record_and_chunks(client, fake_store, paper_pdf):
    headers = register_and_login(client)
    paper_id = upload(client, headers, paper_pdf).json()["paper_id"]
    assert any(c["metadata"]["paper_id"] == paper_id for c in fake_store.chunks.values())

    assert client.delete(f"/papers/{paper_id}", headers=headers).status_code == 200
    assert client.get(f"/papers/{paper_id}", headers=headers).status_code == 404
    assert not any(c["metadata"]["paper_id"] == paper_id for c in fake_store.chunks.values())


def test_audit_log_has_no_content(client, paper_pdf):
    headers = register_and_login(client, "dave", "super-secret-pass-1")
    upload(client, headers, paper_pdf)
    client.post("/query", headers=headers, json={"question": "what is the secret question text?"})
    from services import settings

    log = (settings.storage_dir() / "audit.log").read_text()
    assert "super-secret-pass-1" not in log
    assert "secret question text" not in log
    assert "ChestX-ray14" not in log
    actions = [e["action"] for e in client.get("/auth/activity", headers=headers).json()["events"]]
    assert {"upload", "query", "login"} <= set(actions)


# --- Rate limiting ------------------------------------------------------------

def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_ANALYSIS", "2/60")
    headers = register_and_login(client)
    codes = [client.get("/gaps/baseline", headers=headers).status_code for _ in range(3)]
    assert codes[:2] == [200, 200]
    assert codes[2] == 429


def test_login_attempts_limited(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_LOGIN", "3/300")
    register_and_login(client, "erin")  # uses 1 register + 1 login slot
    codes = [client.post("/auth/login", data={"username": "erin", "password": "bad-guess-x"}).status_code for _ in range(3)]
    assert 429 in codes


def test_security_headers(client):
    r = client.get("/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"


def test_secret_is_generated_once_and_kept(monkeypatch):
    from services import auth, settings

    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.setattr(auth, "_fallback_secret", None)
    first = auth._secret()
    assert settings.jwt_secret_file().read_text().strip() == first
    monkeypatch.setattr(auth, "_fallback_secret", None)  # simulate a server restart
    assert auth._secret() == first


def test_same_pdf_twice_is_refused(client, paper_pdf):
    headers = register_and_login(client)
    first = upload(client, headers, paper_pdf).json()["paper_id"]
    r = upload(client, headers, paper_pdf, "renamed-copy.pdf")
    assert r.status_code == 409
    assert first in r.json()["detail"]
    # Another user may upload the same PDF: papers are per user.
    other = register_and_login(client, "zoe")
    assert upload(client, other, paper_pdf).status_code == 200


def test_delete_duplicates_keeps_newest(client, fake_store, paper_pdf):
    from services import paper_store

    headers = register_and_login(client)
    keep = upload(client, headers, paper_pdf).json()["paper_id"]
    user_id = client.get("/auth/me", headers=headers).json()["user_id"]
    # Simulate copies uploaded before duplicate checking existed (no hash).
    original = paper_store.get_paper(keep, user_id)
    for i in range(2):
        paper_store.save_paper(f"old-{i}", original["filename"], original["fields"], user_id)
    data = paper_store._read_all()
    for i in range(2):
        data[f"old-{i}"]["uploaded_at"] = f"2020-01-0{i + 1}T00:00:00+00:00"
    paper_store._write_all(data)

    r = client.delete("/papers/duplicates", headers=headers)
    assert r.status_code == 200
    assert r.json()["removed"] == 2 and r.json()["papers_left"] == 1
    assert keep in client.get("/papers", headers=headers).json()
