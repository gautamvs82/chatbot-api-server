import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import jwt
import pytest
from fastapi.testclient import TestClient

import chatbot.chatbot_conversation as chatbot_conversation
import chatbot.relational_database as relational_database
from chatbot.auth import (AuthSettings, create_access_token, decode_access_token, hash_password, verify_password)
from chatbot.llm import LlmSettings
from chatbot.main import app

SECRET = "unit-test-secret-unit-test-secret!!"
PASSWORD_HASH = hash_password("correct horse")


def token_for(username, secret=SECRET, minutes=60):
    return create_access_token(username, secret, minutes)[0]


def bearer(username="alice", **kwargs):
    return {"Authorization": "Bearer " + token_for(username, **kwargs)}


# --- passwords and tokens ---

def test_passwords_are_salted_and_verified():
    first, second = hash_password("correct horse"), hash_password("correct horse")
    assert first != second and "correct horse" not in first
    assert verify_password("correct horse", first)
    assert not verify_password("Correct horse", first)
    assert not verify_password("", first)


@pytest.mark.parametrize("stored", ["", "garbage", "scrypt$1$2$3$x$y", "md5$1$2$3$4$5", "scrypt$a$b$c$d$e"])
def test_a_malformed_stored_hash_never_verifies(stored):
    assert verify_password("anything", stored) is False


def test_a_token_gives_back_its_user():
    assert decode_access_token(token_for("alice"), SECRET) == "alice"


def test_forged_altered_and_expired_tokens_are_refused():
    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token(token_for("alice", secret="another-secret-another-secret-12"), SECRET)
    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token(token_for("alice", minutes=-1), SECRET)
    token = token_for("alice")
    header, payload, signature = token.split(".")
    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token(".".join([header, token_for("bob").split(".")[1], signature]), SECRET)
    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token("not a token", SECRET)


def test_a_token_that_says_it_needs_no_signature_is_refused():
    unsigned = jwt.encode({"sub": "alice", "iss": "chatbot-api", "exp": int(time.time()) + 60}, key=None,
                          algorithm="none")
    with pytest.raises(jwt.InvalidTokenError):
        decode_access_token(unsigned, SECRET)


def test_a_token_from_another_issuer_or_without_a_subject_is_refused():
    soon = int(time.time()) + 60
    for claims in ({"sub": "alice", "iss": "someone-else", "exp": soon}, {"iss": "chatbot-api", "exp": soon},
                   {"sub": "alice", "iss": "chatbot-api"}):
        with pytest.raises(jwt.InvalidTokenError):
            decode_access_token(jwt.encode(claims, SECRET, algorithm="HS256"), SECRET)


def test_the_server_needs_a_long_enough_secret(monkeypatch):
    monkeypatch.delenv("AUTH_SECRET", raising=False)
    with pytest.raises(Exception):
        AuthSettings(_env_file=None)
    with pytest.raises(Exception):
        AuthSettings(_env_file=None, secret="too short")
    assert AuthSettings(_env_file=None, secret="s" * 32).token_minutes == 60


# --- the API ---

@pytest.fixture
def database(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", SECRET)
    database = MagicMock()
    database.get_user.side_effect = lambda name: SimpleNamespace(username="alice", password_hash=PASSWORD_HASH) \
        if name == "alice" else None
    database.is_user_locked.return_value = False
    database.acquire_turn_lock.return_value = "lock"
    database.get_last_status.return_value = {"status": "open", "created_at": "2026-12-14T09:59:00Z"}
    database.get_chat_bot_state.return_value = {}
    database.get_message_history.return_value = []
    for module in (relational_database.RelationalDatabase, chatbot_conversation.RelationalDatabase):
        monkeypatch.setattr(module, "get_instance", lambda: database)
    monkeypatch.setattr("chatbot.main.get_llm_settings", lambda: LlmSettings(_env_file=None, warm_up=False))
    return database


@pytest.fixture
def client(database):
    with TestClient(app) as client:
        yield client


def login(client, username="alice", password="correct horse"):
    return client.post("/api/login", json={"username": username, "password": password})


def test_login_gives_a_token_for_the_user(client, database):
    response = login(client)
    assert response.status_code == 200
    body = response.json()
    assert body["username"] == "alice" and body["token_type"] == "bearer" and body["expires_in"] == 3600
    assert decode_access_token(body["access_token"], SECRET) == "alice"
    database.record_successful_login.assert_called_once_with("alice")


def test_a_successful_login_is_recorded_for_the_dashboard_and_a_failed_one_is_not(client, database):
    login(client, password="wrong")
    login(client, username="mallory")
    database.record_login.assert_not_called()
    login(client)
    database.record_login.assert_called_once_with("alice")


def test_a_login_works_even_if_it_cant_be_recorded(client, database):
    database.record_login.side_effect = RuntimeError("database went away")
    assert login(client).status_code == 200


def test_every_failed_login_looks_the_same(client, database):
    wrong_password = login(client, password="wrong")
    unknown_user = login(client, username="mallory")
    database.is_user_locked.return_value = True
    locked = login(client)
    for response in (wrong_password, unknown_user, locked):
        assert response.status_code == 401
        assert response.json() == wrong_password.json()
        assert "access_token" not in response.text
    assert unknown_user.headers["www-authenticate"] == "Bearer"


def test_wrong_passwords_are_counted_and_locked_users_are_not_checked(client, database, monkeypatch):
    login(client, password="wrong")
    database.record_failed_login.assert_called_once_with("alice", 5, 15)
    database.is_user_locked.return_value = True
    database.record_failed_login.reset_mock()
    checked = []
    monkeypatch.setattr("chatbot.main.verify_unknown_user", lambda: checked.append(1))
    assert login(client).status_code == 401, "a locked user can't log in, even with the right password"
    database.record_failed_login.assert_not_called()
    assert checked, "a locked user's login takes as long as any other, so the time gives nothing away"


@pytest.mark.parametrize("method, path", [("post", "/api/create-conversation"), ("post", "/api/update-conversation"),
                                          ("post", "/api/close-conversation")])
def test_the_api_needs_a_valid_token(client, database, method, path):
    body = {"username": "alice", "channel": "x", "conversation_id": "c", "message_id": "m", "message": "hi",
            "sent_at": "now", "closed_by": "alice", "close_reason": "done"}
    for headers in ({}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer "},
                    {"Authorization": "Bearer junk"}, bearer(minutes=-5),
                    bearer(secret="another-secret-another-secret-12")):
        response = getattr(client, method)(path, json=body, headers=headers)
        assert response.status_code == 401, headers
        assert response.headers["www-authenticate"] == "Bearer"
    database.insert_conversation.assert_not_called()
    database.add_message.assert_not_called()


@pytest.mark.parametrize("path", ["/api/create-conversation", "/api/update-conversation", "/api/close-conversation"])
def test_users_only_reach_their_own_conversations(client, database, path):
    body = {"username": "bob", "channel": "x", "conversation_id": "c", "message_id": "m", "message": "hi",
            "sent_at": "now", "closed_by": "alice", "close_reason": "done"}
    response = client.post(path, json=body, headers=bearer("alice"))
    assert response.status_code == 403
    database.insert_conversation.assert_not_called()
    database.add_message.assert_not_called()
    database.add_close_status.assert_not_called()


def test_a_user_with_a_token_can_use_the_api(client, database, monkeypatch):
    monkeypatch.setattr(chatbot_conversation.ChatBotConversation, "create", lambda self, username: "CONV#1")
    monkeypatch.setattr(chatbot_conversation.ChatBotConversation, "get_status",
                        lambda self, username, conversation_id: {"status": "open", "created_at": "now"})
    response = client.post("/api/create-conversation", json={"username": "alice", "channel": "web"},
                           headers=bearer("alice"))
    assert response.status_code == 200, response.text
    assert response.json()["conversation_id"] == "CONV#1"


def test_health_checks_stay_open(client, database):
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_the_server_won_t_start_without_a_secret(database, monkeypatch):
    monkeypatch.delenv("AUTH_SECRET")
    monkeypatch.chdir("/")
    with pytest.raises(Exception):
        with TestClient(app):
            pass
