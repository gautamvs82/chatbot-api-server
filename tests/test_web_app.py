import json

import httpx
import pytest
from fastapi.testclient import TestClient

from chatbot.web.app import DEFAULT_HOST, DEFAULT_PORT, WebSettings, create_app, main

SSE = b'data: {"event": "message-update", "data": {"message": "Hi"}}\r\n\r\n'


TOKEN = "api-token-from-login"
SEEN = []


def api_handler(request: httpx.Request) -> httpx.Response:
    SEEN.append(request)
    if request.url.path == "/api/login":
        body = json.loads(request.content)
        if body == {"username": "alice", "password": "correct horse"}:
            return httpx.Response(200, json={"username": "alice", "access_token": TOKEN, "token_type": "bearer",
                                             "expires_in": 3600})
        return httpx.Response(401, json={"detail": "Invalid username or password"})
    if request.headers.get("authorization") != "Bearer " + TOKEN:
        return httpx.Response(401, json={"detail": "Not authenticated"})
    if request.url.path == "/api/update-conversation":
        async def stream():
            yield SSE
        return httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})
    if request.url.path == "/api/create-conversation":
        return httpx.Response(200, json={"conversation_id": "abc", "echo": request.content.decode()})
    return httpx.Response(400, json={"detail": "Bad Request"})


@pytest.fixture
def anonymous_client():
    SEEN.clear()
    with TestClient(create_app(api_url="http://api", transport=httpx.MockTransport(api_handler)),
                    base_url="https://web.test") as c:
        yield c


@pytest.fixture
def client(anonymous_client):
    response = anonymous_client.post("/auth/login", json={"username": "alice", "password": "correct horse"})
    assert response.status_code == 200
    return anonymous_client


def test_serves_the_chat_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Support chat" in response.text


def test_proxies_json_requests_and_errors(client):
    ok = client.post("/api/create-conversation", json={"username": "u", "channel": "web"})
    assert ok.status_code == 200 and ok.json()["conversation_id"] == "abc"
    assert '"username":"u"' in ok.json()["echo"].replace(" ", "")
    bad = client.post("/api/close-conversation", json={})
    assert bad.status_code == 400 and bad.json() == {"detail": "Bad Request"}


def test_passes_on_event_streams(client):
    response = client.post("/api/update-conversation", json={})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == SSE


def test_unreachable_api_gives_502():
    def refuse(request):
        raise httpx.ConnectError("refused")
    with TestClient(create_app(api_url="http://api", transport=httpx.MockTransport(refuse))) as c:
        assert c.post("/auth/login", json={"username": "alice", "password": "x"}).status_code == 502


def test_defaults_to_all_interfaces_on_9233(monkeypatch):
    for name in ("CHATBOT_WEB_HOST", "CHATBOT_WEB_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir("/")  # no .env
    settings = WebSettings()
    assert (settings.host, settings.port) == ("0.0.0.0", 9233) == (DEFAULT_HOST, DEFAULT_PORT)


def run_main(monkeypatch, argv, env=None):
    calls = {}
    monkeypatch.chdir("/")
    for name in ("CHATBOT_WEB_HOST", "CHATBOT_WEB_PORT"):
        monkeypatch.delenv(name, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr("chatbot.web.app.uvicorn.run", lambda app, host, port, workers, **tls: calls.update(
        host=host, port=port, workers=workers, **tls))
    main(argv)
    return calls


def test_host_and_port_come_from_flags_or_environment(monkeypatch):
    assert run_main(monkeypatch, []) == {"host": "0.0.0.0", "port": 9233, "workers": 1}
    assert run_main(monkeypatch, ["--host", "127.0.0.1", "--port", "8000"]) == \
        {"host": "127.0.0.1", "port": 8000, "workers": 1}
    assert run_main(monkeypatch, [], {"CHATBOT_WEB_HOST": "::1", "CHATBOT_WEB_PORT": "7000"}) == \
        {"host": "::1", "port": 7000, "workers": 1}
    assert run_main(monkeypatch, ["--port", "1"], {"CHATBOT_WEB_PORT": "7000"})["port"] == 1


def test_api_certificate_is_always_verified():
    import ssl
    from chatbot.web.app import api_ssl_context
    for context in (api_ssl_context(None), api_ssl_context("")):
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname


def test_a_missing_ca_certificate_file_is_an_error_not_a_silent_fallback():
    from chatbot.web.app import api_ssl_context
    with pytest.raises(FileNotFoundError):
        api_ssl_context("/nonexistent/server.crt")


def test_warns_about_plain_http_to_another_host(capsys):
    create_app(api_url="http://api.example.com")
    assert "plain HTTP" in capsys.readouterr().out
    create_app(api_url="http://localhost:5090")
    create_app(api_url="https://api.example.com")
    assert capsys.readouterr().out == ""


def test_serves_https_when_given_a_certificate_and_key(monkeypatch, tmp_path):
    cert, key = tmp_path / "s.crt", tmp_path / "s.key"
    cert.write_text("c"), key.write_text("k")
    calls = run_main(monkeypatch, ["--ssl-certfile", str(cert), "--ssl-keyfile", str(key)])
    assert calls == {"host": "0.0.0.0", "port": 9233, "workers": 1, "ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    env = {"CHATBOT_WEB_SSL_CERTFILE": str(cert), "CHATBOT_WEB_SSL_KEYFILE": str(key)}
    assert run_main(monkeypatch, [], env)["ssl_keyfile"] == str(key)


def test_a_certificate_needs_its_key_and_must_exist(monkeypatch, tmp_path):
    cert = tmp_path / "s.crt"
    cert.write_text("c")
    with pytest.raises(SystemExit):
        run_main(monkeypatch, ["--ssl-certfile", str(cert)])
    with pytest.raises(SystemExit):
        run_main(monkeypatch, ["--ssl-certfile", str(cert), "--ssl-keyfile", str(tmp_path / "missing.key")])


# --- login and sessions ---

def test_the_page_is_public_but_the_api_needs_a_login(anonymous_client):
    assert anonymous_client.get("/").status_code == 200
    assert anonymous_client.get("/healthz").status_code == 200
    assert anonymous_client.get("/auth/me").status_code == 401
    response = anonymous_client.post("/api/create-conversation", json={})
    assert response.status_code == 401
    assert not [r for r in SEEN if r.url.path != "/api/login"], "an unauthenticated call reached the API"


def test_login_sets_a_locked_down_cookie_and_never_shows_the_token(anonymous_client):
    response = anonymous_client.post("/auth/login", json={"username": "alice", "password": "correct horse"})
    assert response.status_code == 200 and response.json() == {"username": "alice"}
    assert TOKEN not in response.text
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "secure" in cookie
    assert TOKEN not in cookie
    assert anonymous_client.get("/auth/me").json() == {"username": "alice"}


def test_wrong_credentials_give_no_session(anonymous_client):
    response = anonymous_client.post("/auth/login", json={"username": "alice", "password": "wrong"})
    assert response.status_code == 401 and "set-cookie" not in response.headers
    assert anonymous_client.get("/auth/me").status_code == 401


def test_the_api_gets_the_token_and_not_the_browsers_credentials(client):
    SEEN.clear()
    client.post("/api/create-conversation", json={}, headers={"Authorization": "Bearer forged", "X-Test": "1"})
    call = SEEN[-1]
    assert call.headers["authorization"] == "Bearer " + TOKEN
    assert "cookie" not in call.headers


def test_the_api_login_is_only_reachable_through_the_login_route(client):
    assert client.post("/api/login", json={"username": "alice", "password": "correct horse"}).status_code == 404


def test_logout_ends_the_session(client):
    assert client.post("/auth/logout").status_code == 200
    assert client.get("/auth/me").status_code == 401
    assert client.post("/api/create-conversation", json={}).status_code == 401


def test_a_stolen_old_session_id_does_not_survive_logout(client):
    old = client.cookies.get("chatbot_session")
    client.post("/auth/logout")
    client.cookies.set("chatbot_session", old)
    assert client.get("/auth/me").status_code == 401


def test_logging_in_again_replaces_the_session_id(client):
    first = client.cookies.get("chatbot_session")
    client.post("/auth/login", json={"username": "alice", "password": "correct horse"})
    assert client.cookies.get("chatbot_session") != first
    client.cookies.set("chatbot_session", first)
    assert client.get("/auth/me").status_code == 401


def test_cross_site_requests_are_refused(client):
    assert client.post("/api/create-conversation", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/create-conversation", json={}, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.post("/auth/logout", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/auth/login", json={"username": "alice", "password": "correct horse"},
                       headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/create-conversation", json={}, headers={"Origin": "https://web.test"}).status_code == 200


def test_an_expired_session_has_to_log_in_again(client, monkeypatch):
    import chatbot.web.app as web
    now = web.time.monotonic()
    monkeypatch.setattr(web.time, "monotonic", lambda: now + 3601)
    assert client.get("/auth/me").status_code == 401


def test_a_token_the_api_no_longer_accepts_ends_the_session():
    def api(request):
        if request.url.path == "/api/login":
            return httpx.Response(200, json={"username": "alice", "access_token": "t", "expires_in": 3600})
        return httpx.Response(401, json={"detail": "Invalid or expired token"})
    with TestClient(create_app(api_url="http://api", transport=httpx.MockTransport(api)),
                    base_url="https://web.test") as c:
        c.post("/auth/login", json={"username": "alice", "password": "x"})
        assert c.post("/api/create-conversation", json={}).status_code == 401
        assert c.get("/auth/me").status_code == 401


def test_the_cookie_is_not_marked_secure_for_a_plain_http_page():
    with TestClient(create_app(api_url="http://api", transport=httpx.MockTransport(api_handler)),
                    base_url="http://web.test") as c:
        response = c.post("/auth/login", json={"username": "alice", "password": "correct horse"})
        assert "secure" not in response.headers["set-cookie"].lower()


def test_it_runs_as_one_process_even_when_the_environment_asks_for_more(monkeypatch):
    # The API's image sets WEB_CONCURRENCY, which uvicorn reads as its worker count
    assert run_main(monkeypatch, [], {"WEB_CONCURRENCY": "4"})["workers"] == 1
