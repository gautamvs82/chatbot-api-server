import re
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import chatbot.chatbot_conversation as chatbot_conversation
import chatbot.relational_database as relational_database
from chatbot.llm import LlmSettings
from chatbot.main import app


@pytest.fixture
def database(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", "x" * 32)
    database = MagicMock()
    monkeypatch.setattr(relational_database.RelationalDatabase, "get_instance", lambda: database)
    # Starting the app would otherwise warm up the real model
    monkeypatch.setattr("chatbot.main.get_llm_settings", lambda: LlmSettings(_env_file=None, warm_up=False))
    return database


def test_health_needs_nothing_but_the_process(database):
    database.is_reachable.side_effect = RuntimeError("database went away")
    with TestClient(app) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_when_the_database_is_reachable(database):
    database.is_reachable.return_value = True
    with TestClient(app) as client:
        response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["database"] == "ok"


def test_not_ready_without_the_database(database):
    database.is_reachable.side_effect = RuntimeError("database went away")
    with TestClient(app) as client:
        response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["database"] == "unreachable"


def test_conversations_created_in_the_same_second_get_different_ids(monkeypatch):
    conversation = chatbot_conversation.ChatBotConversation.__new__(chatbot_conversation.ChatBotConversation)
    conversation.relational_database = MagicMock()
    conversation.relational_database.insert_conversation.side_effect = lambda _user, conversation_id, _at: \
        conversation_id
    ids = {conversation.create("user") for _ in range(100)}
    assert len(ids) == 100
    assert all(re.fullmatch(r"CONV#\d{14}-[0-9a-f]{12}", conversation_id) for conversation_id in ids)


@pytest.mark.parametrize("prepared_statements, connect_args", [(True, {}), (False, {"prepare_threshold": None})])
def test_prepared_statements_can_be_turned_off_for_pgbouncer(monkeypatch, prepared_statements, connect_args):
    monkeypatch.setenv("DATABASE_PREPARED_STATEMENTS", str(prepared_statements).lower())
    for name, value in {"DATABASE_HOST": "db", "DATABASE_NAME": "chatbot", "USER_NAME": "chatbot",
                        "PASSWORD": "secret"}.items():
        monkeypatch.setenv(name, value)
    create_engine = MagicMock()
    monkeypatch.setattr(relational_database, "create_engine", create_engine)
    monkeypatch.setattr(relational_database.RelationalDatabase, "create_tables", lambda self: None)
    relational_database.RelationalDatabase()
    assert create_engine.call_args.kwargs["connect_args"] == connect_args
    url = create_engine.call_args.args[0]
    assert (url.host, url.database) == ("db", "chatbot")


def test_load_balancer_only_serves_https():
    from pathlib import Path
    nginx = Path("deploy/nginx/nginx.conf").read_text()
    listens = re.findall(r"^\s*listen\s+([^;]+);", nginx, re.MULTILINE)
    # The API and Grafana, and the web app's page. All HTTPS, none plain.
    assert listens == ["443 ssl", "9233 ssl"]
    assert "ssl_protocols TLSv1.2 TLSv1.3;" in nginx
    compose = Path("compose.yaml").read_text()
    assert ":443\"" in compose and ":80\"" not in compose
    # The key is only ever mounted, never copied into an image or committed
    gitignore = Path(".gitignore").read_text()
    assert "deploy/certs/*.key" in gitignore and "deploy/certs/*.crt" in gitignore


def test_the_web_container_only_gets_the_public_certificate_and_no_port_of_its_own():
    from pathlib import Path
    compose = Path("compose.yaml").read_text()
    web = compose.split("\n  web:")[1].split("\n  nginx:")[0]
    assert "ports:" not in web, "it is reached through the load balancer"
    assert "server.key" not in web, "the private key stays with the load balancer"
    assert "./deploy/certs/server.crt:/certs/server.crt:ro" in web
    assert "CHATBOT_WEB_API_URL: https://" in web, "it calls the API over HTTPS"
    assert 'CHATBOT_WEB_COOKIE_SECURE: "true"' in web
    # nginx must pass the port on in Host, or the web app refuses the browser's own requests as cross-site
    assert "proxy_set_header Host $http_host;" in Path("deploy/nginx/nginx.conf").read_text()


def test_the_certificate_script_covers_the_name_the_web_container_uses():
    from pathlib import Path
    assert "DNS:nginx" in Path("deploy/certs/generate.sh").read_text()
