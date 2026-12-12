"""Integration test for an invalid order id.

Runs a whole conversation through the HTTP API with the real Ollama model and PostgreSQL database. Uses the cashback
flow, as in the conversation where this was reported. The delivery tracking and address change flows handle an
invalid order id the same way. Run with: uv run pytest -m integration
"""
import pytest

from chatbot.chatbot_conversation import ChatBotConversation

pytestmark = pytest.mark.integration

INVALID_ORDER_ID = "ORD-0000123313424124"
VALID_ORDER_ID = "ORD-0000123"


@pytest.fixture
def cashback_lookups(monkeypatch):
    """Records the order ids the bot looks up, while the mock backend still answers as usual."""
    lookups = []
    mock_lookup = ChatBotConversation.get_cashback_details

    def get_cashback_details(self, order_id):
        lookups.append(order_id)
        return mock_lookup(self, order_id)

    monkeypatch.setattr(ChatBotConversation, "get_cashback_details", get_cashback_details)
    return lookups


def test_invalid_order_id_is_reported_and_the_corrected_one_is_checked(chat, cashback_lookups):
    replies = chat.send("I was promised a cashback on my last purchase but I haven't received it yet")

    assert replies == ["Could you please share the order id for which you haven't received the cashback ? "
                       "It looks like ORD-1234567."]

    replies = chat.send("The order id is %s" % INVALID_ORDER_ID)

    assert replies == ["The order id ORD-0000123313424124 you provided is invalid. A valid order id looks like "
                       "ORD-1234567, with 7 digits after ORD-. Could you please check and share the correct order id ?"]
    assert cashback_lookups == []
    state = chat.state()
    assert state["primary_focus_intent"] == "CASHBACK_NOT_RECEIVED"
    assert state["cashback_not_received"]["status"] == "COLLECTING_SLOTS"
    assert state["cashback_not_received"]["order_id"] is None

    replies = chat.send("Sorry, it is %s" % VALID_ORDER_ID)

    assert replies == [
        "I'm checking the cashback details for order ORD-0000123 ...",
        "Cashback of 150.00 rupees for order ORD-0000123 is being processed and will be credited to your wallet "
        "by 2026-12-20.",
    ]
    assert cashback_lookups == [VALID_ORDER_ID]
    state = chat.state()
    assert state["cashback_not_received"]["status"] == "COMPLETED"
    assert state["cashback_not_received"]["order_id"] == VALID_ORDER_ID
