from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import chatbot.chatbot_conversation as chatbot_conversation
from chatbot.data_model import ChatBotState
from chatbot.auth import create_access_token
from chatbot.llm import LlmSettings
from chatbot.main import app

SECRET = "turn-lock-test-secret-turn-lock-test"
# The API checks that the token's user is the one in the request
AUTH = {"Authorization": "Bearer " + create_access_token("user", SECRET, minutes=60)[0]}

TOKEN = "lock-token"
PAYLOAD = {"username": "user", "conversation_id": "conv", "message_id": "msg-1",
           "message": "Where is my order ORD-1000001 ?", "sent_at": "2026-12-14T10:00:00Z"}


@pytest.fixture
def database(monkeypatch):
    monkeypatch.setenv("AUTH_SECRET", SECRET)
    # The endpoint builds a real ChatBotConversation, with the database and the LLM replaced
    database = MagicMock()
    database.acquire_turn_lock.return_value = TOKEN
    database.get_last_status.return_value = {"status": "open", "created_at": "2026-12-14T09:59:00Z"}
    database.get_chat_bot_state.return_value = {}
    database.get_message_history.return_value = []
    monkeypatch.setattr(chatbot_conversation.RelationalDatabase, "get_instance", lambda: database)
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = ChatBotState()
    monkeypatch.setattr(chatbot_conversation, "get_base_llm", lambda: llm)
    monkeypatch.setattr(chatbot_conversation, "get_llm_settings", lambda: LlmSettings(_env_file=None, warm_up=False))
    # Starting the app would otherwise warm up the real model
    monkeypatch.setattr("chatbot.main.get_llm_settings", lambda: LlmSettings(_env_file=None, warm_up=False))
    monkeypatch.setattr(chatbot_conversation.time, "sleep", lambda _: None)
    database.llm = llm
    return database


def post_message(client, message=None):
    payload = {**PAYLOAD, "message": message} if message else PAYLOAD
    with client.stream("POST", "/api/update-conversation", json=payload) as response:
        response.read()
        return response


def test_a_message_takes_the_turn_lock_and_releases_it_once_the_replies_are_sent(database):
    with TestClient(app, headers=AUTH) as client:
        response = post_message(client)
    assert response.status_code == 200
    assert b"message-complete" in response.content
    database.acquire_turn_lock.assert_called_once_with("user", "conv")
    database.release_turn_lock.assert_called_once_with("user", "conv", TOKEN)


def test_the_lock_is_taken_before_the_state_is_loaded(database):
    calls = []
    database.acquire_turn_lock.side_effect = lambda *_: calls.append("lock") or TOKEN
    database.get_chat_bot_state.side_effect = lambda **_: calls.append("load state") or {}
    with TestClient(app, headers=AUTH) as client:
        post_message(client)
    assert calls == ["lock", "load state"]


def test_a_message_gets_409_while_another_message_in_the_conversation_is_processed(database):
    database.acquire_turn_lock.return_value = None
    with TestClient(app, headers=AUTH) as client:
        response = post_message(client)
    assert response.status_code == 409
    database.get_chat_bot_state.assert_not_called()
    database.add_message.assert_not_called()
    database.release_turn_lock.assert_not_called()


def test_the_lock_is_released_when_the_conversation_is_closed(database):
    database.get_last_status.return_value = {"status": "closed"}
    with TestClient(app, headers=AUTH) as client:
        response = post_message(client)
    assert response.status_code == 400
    database.release_turn_lock.assert_called_once_with("user", "conv", TOKEN)


def test_the_lock_is_released_when_processing_the_message_fails(database):
    database.get_chat_bot_state.side_effect = RuntimeError("database went away")
    with TestClient(app, headers=AUTH) as client:
        response = post_message(client)
    assert response.status_code == 500
    database.release_turn_lock.assert_called_once_with("user", "conv", TOKEN)


def test_unlocking_twice_releases_the_lock_once(database):
    conversation = chatbot_conversation.ChatBotConversation()
    assert conversation.lock_turn("user", "conv")
    conversation.unlock_turn("user", "conv")
    conversation.unlock_turn("user", "conv")
    database.release_turn_lock.assert_called_once_with("user", "conv", TOKEN)


def test_a_failed_release_does_not_fail_the_turn(database):
    database.release_turn_lock.side_effect = RuntimeError("database went away")
    conversation = chatbot_conversation.ChatBotConversation()
    conversation.lock_turn("user", "conv")
    conversation.unlock_turn("user", "conv")
    assert conversation.turn_lock_token is None


@pytest.mark.parametrize("message, llm_error, outcome", [
    ("Where is my order ORD-1000001 ?", None, "answered"),
    # The message names a flow, so its keywords are enough
    ("Where is my order ORD-1000001 ?", TimeoutError("The LLM was still replying after 60s"), "keyword-fallback"),
    ("Hello there", TimeoutError("The LLM was still replying after 60s"), "failed"),
    ("Ok, thanks", None, "not-needed"),
])
def test_the_header_says_how_the_message_was_handled(database, message, llm_error, outcome):
    if llm_error:
        database.llm.with_structured_output.return_value.invoke.side_effect = llm_error
    with TestClient(app, headers=AUTH) as client:
        response = post_message(client, message)
    assert response.status_code == 200
    assert response.headers["X-Chatbot-LLM"] == outcome


def unreachable_llm():
    raise ConnectionError("Failed to connect to Ollama")


def test_a_conversation_can_be_created_while_the_llm_server_is_down(database, monkeypatch):
    monkeypatch.setattr(chatbot_conversation, "get_base_llm", unreachable_llm)
    database.insert_conversation.side_effect = lambda _user, conversation_id, _at: conversation_id
    database.get_conversation_status.return_value = {"status": "open", "created_at": "2026-12-14T10:00:00Z"}
    with TestClient(app, headers=AUTH) as client:
        response = client.post("/api/create-conversation", json={"username": "user", "channel": "chat"})
    assert response.status_code == 200


@pytest.mark.parametrize("message, outcome", [("Where is my order ORD-1000001 ?", "keyword-fallback"),
                                              ("Hello there", "failed")])
def test_a_message_falls_back_while_the_llm_server_is_down(database, monkeypatch, message, outcome):
    monkeypatch.setattr(chatbot_conversation, "get_base_llm", unreachable_llm)
    with TestClient(app, headers=AUTH) as client:
        response = post_message(client, message)
    assert response.status_code == 200
    assert response.headers["X-Chatbot-LLM"] == outcome
