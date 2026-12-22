import json
import os
import time
from datetime import datetime

import pytest
import requests

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = "llama3.2:3b"
USERNAME = "integration.test"


def _skip_unless_ollama_has_the_model():
    try:
        models = requests.get("%s/api/tags" % OLLAMA_URL, timeout=3).json().get("models", [])
    except requests.RequestException as error:
        pytest.skip("Ollama isn't reachable at %s: %s" % (OLLAMA_URL, error))
    if not any(model.get("name") == MODEL_NAME for model in models):
        pytest.skip("Ollama doesn't have %s. Run: ollama pull %s" % (MODEL_NAME, MODEL_NAME))


def _skip_unless_the_database_is_reachable():
    from chatbot.relational_database import RelationalDatabase
    try:
        RelationalDatabase.get_instance()
    except Exception as error:
        pytest.skip("PostgreSQL isn't reachable with the settings in .env: %s" % error)


@pytest.fixture(scope="session")
def client():
    # The server reads .env and resources/ from the current directory
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(project_root)
    _skip_unless_ollama_has_the_model()
    _skip_unless_the_database_is_reachable()
    from fastapi.testclient import TestClient
    from chatbot.auth import create_access_token
    from chatbot.main import app
    # The API signs and checks its tokens with AUTH_SECRET, so a test secret and a token for the test user do
    os.environ["AUTH_SECRET"] = "integration-test-secret-integration-test"
    token, _ = create_access_token(USERNAME, os.environ["AUTH_SECRET"], minutes=60)
    with TestClient(app, headers={"Authorization": "Bearer " + token}) as test_client:
        yield test_client


class ChatSession:
    """A conversation driven through the HTTP API, as the frontend does it."""

    def __init__(self, client):
        self.client = client
        response = client.post("/api/create-conversation", json={"username": USERNAME, "channel": "chat"})
        assert response.status_code == 200, response.text
        self.conversation_id = response.json()["conversation_id"]
        self.message_count = 0

    def send(self, message):
        """Sends a customer message and returns the bot's replies, in order."""
        self.message_count += 1
        payload = {
            "username": USERNAME,
            "conversation_id": self.conversation_id,
            "message_id": "integration-msg-%d-%d" % (time.time_ns(), self.message_count),
            "message": message,
            "sent_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        replies, completed = [], False
        with self.client.stream("POST", "/api/update-conversation", json=payload) as response:
            assert response.status_code == 200, response.read()
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[len("data:"):].strip())
                if event["event"] == "message-update":
                    replies.append(event["data"]["message"])
                elif event["event"] == "message-complete":
                    completed = True
        assert completed, "The server didn't send message-complete"
        return replies

    def state(self):
        from chatbot.relational_database import RelationalDatabase
        return RelationalDatabase.get_instance().get_chat_bot_state(USERNAME, self.conversation_id)

    def close(self):
        self.client.post("/api/close-conversation", json={
            "username": USERNAME, "conversation_id": self.conversation_id,
            "closed_by": "integration-test", "close_reason": "Test finished"})


@pytest.fixture
def chat(client):
    session = ChatSession(client)
    yield session
    session.close()


def _record_lookups(monkeypatch, method_name):
    """Records the order ids passed to a mock backend method, while the mock still answers as usual."""
    from chatbot.chatbot_conversation import ChatBotConversation
    lookups = []
    mock_lookup = getattr(ChatBotConversation, method_name)

    def recording_lookup(self, order_id):
        lookups.append(order_id)
        return mock_lookup(self, order_id)

    monkeypatch.setattr(ChatBotConversation, method_name, recording_lookup)
    return lookups


@pytest.fixture
def cashback_lookups(monkeypatch):
    """The order ids the bot looked up cashback details for."""
    return _record_lookups(monkeypatch, "get_cashback_details")


@pytest.fixture
def delivery_lookups(monkeypatch):
    """The order ids the bot looked up delivery details for."""
    return _record_lookups(monkeypatch, "get_delivery_delay_details")


@pytest.fixture
def promo_backend(monkeypatch):
    """Sets the promo code policy and cart value the backend reports.

    The mock backend in ChatBotConversation has a fixed expiry date of 2026-12-31, which is checked against today's
    date, so whether a code counts as expired would depend on the day the tests run. Each test sets its own instead.
    """
    from chatbot.chatbot_conversation import ChatBotConversation

    def set_backend(expiry_date, minimum_cart_value=1000, cart_value=1200):
        monkeypatch.setattr(ChatBotConversation, "get_promo_code_policy", lambda self, promo_code: {
            "promo_code": promo_code, "expiry_date": expiry_date, "minimum_cart_value": minimum_cart_value})
        monkeypatch.setattr(ChatBotConversation, "get_cart_value", lambda self: cart_value)

    return set_backend
