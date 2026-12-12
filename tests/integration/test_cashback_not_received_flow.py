"""Integration tests for the cashback not received flow.

Run whole conversations through the HTTP API with the real Ollama model and PostgreSQL database. Run with:
uv run pytest -m integration
"""
import pytest

from chatbot.chatbot_conversation import ChatBotConversation

pytestmark = pytest.mark.integration

ORDER_ID = "ORD-0000123"
CHECKING = "I'm checking the cashback details for order ORD-0000123 ..."


@pytest.fixture
def cashback_backend(monkeypatch):
    """Sets what the cashback backend reports for the order.

    The mock backend in ChatBotConversation reports every cashback as pending, so the other outcomes need their own
    data. Tickets for overdue cashback still come from the mock, which returns TKT-CB-<order id>.
    """
    def set_backend(cashback_status, credited_on=None, ineligibility_reason=None):
        monkeypatch.setattr(ChatBotConversation, "get_cashback_details", lambda self, order_id: {
            "order_id": order_id,
            "cashback_status": cashback_status,
            "cashback_amount": 150.0,
            "expected_credit_date": "2026-12-20",
            "credited_on": credited_on,
            "credited_to": "wallet",
            "ineligibility_reason": ineligibility_reason,
        })

    return set_backend


def ask_about_missing_cashback(chat):
    replies = chat.send("I was promised a cashback on my last purchase but I haven't received it yet")

    assert replies == ["Could you please share the order id for which you haven't received the cashback ? "
                       "It looks like ORD-1234567."]
    state = chat.state()
    assert state["primary_focus_intent"] == "CASHBACK_NOT_RECEIVED"
    assert state["cashback_not_received"]["status"] == "COLLECTING_SLOTS"


def assert_cashback_check_finished(state, status, cashback_status, ticket_id=None):
    assert state["global_order_id"] == ORDER_ID
    cashback = state["cashback_not_received"]
    assert cashback["status"] == status
    assert cashback["order_id"] == ORDER_ID
    assert cashback["cashback_status"] == cashback_status
    assert cashback["cashback_amount"] == 150.0
    assert cashback["ticket_id"] == ticket_id
    assert "CASHBACK_NOT_RECEIVED" not in state["active_intents"]


def test_pending_cashback_is_explained_after_the_order_id_is_given(chat):
    # Uses the mock backend as it is: it reports a pending cashback, and nothing compares dates with today
    ask_about_missing_cashback(chat)

    replies = chat.send("The order id is %s" % ORDER_ID)

    assert replies == [
        CHECKING,
        "Cashback of 150.00 rupees for order ORD-0000123 is being processed and will be credited to your wallet "
        "by 2026-12-20.",
    ]
    assert_cashback_check_finished(chat.state(), "COMPLETED", "PENDING")


def test_credited_cashback_points_to_the_wallet_history(chat, cashback_backend):
    cashback_backend("CREDITED", credited_on="2026-12-05")
    ask_about_missing_cashback(chat)

    replies = chat.send("The order id is %s" % ORDER_ID)

    assert replies == [
        CHECKING,
        "Cashback of 150.00 rupees for order ORD-0000123 was already credited to your wallet on 2026-12-05. "
        "Please check your wallet transaction history.",
    ]
    assert_cashback_check_finished(chat.state(), "COMPLETED", "CREDITED")


def test_ineligible_order_gets_the_reason(chat, cashback_backend):
    cashback_backend("NOT_ELIGIBLE", ineligibility_reason="the order was paid with a gift card")
    ask_about_missing_cashback(chat)

    replies = chat.send("The order id is %s" % ORDER_ID)

    assert replies == [
        CHECKING,
        "Order ORD-0000123 is not eligible for cashback as the order was paid with a gift card.",
    ]
    state = chat.state()
    assert_cashback_check_finished(state, "FAILED", "NOT_ELIGIBLE")
    assert "CASHBACK_NOT_RECEIVED" in state["blocked_intents"]


def test_overdue_cashback_raises_a_ticket(chat, cashback_backend):
    cashback_backend("OVERDUE")
    ask_about_missing_cashback(chat)

    replies = chat.send("The order id is %s" % ORDER_ID)

    assert replies == [
        CHECKING,
        "Sorry, the cashback of 150.00 rupees for order ORD-0000123 is delayed. I've raised ticket TKT-CB-ORD-0000123 "
        "and our team will credit it to your wallet within 3 business days.",
    ]
    assert_cashback_check_finished(chat.state(), "COMPLETED", "OVERDUE", ticket_id="TKT-CB-ORD-0000123")
