import httpx
import pytest
from fastapi.testclient import TestClient

from chatbot.web.app import DEFAULT_HOST, DEFAULT_PORT, WebSettings, create_app, main

SSE = b'data: {"event": "message-update", "data": {"message": "Hi"}}\r\n\r\n'


def api_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/update-conversation":
        async def stream():
            yield SSE
        return httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})
    if request.url.path == "/api/create-conversation":
        return httpx.Response(200, json={"conversation_id": "abc", "echo": request.content.decode()})
    return httpx.Response(400, json={"detail": "Bad Request"})


@pytest.fixture
def client():
    with TestClient(create_app(api_url="http://api", transport=httpx.MockTransport(api_handler))) as c:
        yield c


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
        assert c.post("/api/create-conversation", json={}).status_code == 502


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
    monkeypatch.setattr("chatbot.web.app.uvicorn.run", lambda app, host, port, **tls: calls.update(host=host, port=port, **tls))
    main(argv)
    return calls


def test_host_and_port_come_from_flags_or_environment(monkeypatch):
    assert run_main(monkeypatch, []) == {"host": "0.0.0.0", "port": 9233}
    assert run_main(monkeypatch, ["--host", "127.0.0.1", "--port", "8000"]) == {"host": "127.0.0.1", "port": 8000}
    assert run_main(monkeypatch, [], {"CHATBOT_WEB_HOST": "::1", "CHATBOT_WEB_PORT": "7000"}) == \
        {"host": "::1", "port": 7000}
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
    assert calls == {"host": "0.0.0.0", "port": 9233, "ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    env = {"CHATBOT_WEB_SSL_CERTFILE": str(cert), "CHATBOT_WEB_SSL_KEYFILE": str(key)}
    assert run_main(monkeypatch, [], env)["ssl_keyfile"] == str(key)


def test_a_certificate_needs_its_key_and_must_exist(monkeypatch, tmp_path):
    cert = tmp_path / "s.crt"
    cert.write_text("c")
    with pytest.raises(SystemExit):
        run_main(monkeypatch, ["--ssl-certfile", str(cert)])
    with pytest.raises(SystemExit):
        run_main(monkeypatch, ["--ssl-certfile", str(cert), "--ssl-keyfile", str(tmp_path / "missing.key")])
