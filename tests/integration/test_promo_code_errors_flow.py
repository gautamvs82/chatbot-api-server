"""Integration tests for the promo code errors flow.

Runs whole conversations through the HTTP API with the real Ollama model and PostgreSQL database. Run with:
uv run pytest -m integration
"""
import pytest

from chatbot.chatbot_conversation import ChatBotConversation

pytestmark = pytest.mark.integration


@pytest.fixture
def promo_backend(monkeypatch):
    """Sets the promo code policy and cart value the backend reports.

    The mock backend in ChatBotConversation has a fixed expiry date of 2026-12-31, which is checked against today's
    date, so whether a code counts as expired would depend on the day the tests run. Each test sets its own instead.
    """
    def set_backend(expiry_date, minimum_cart_value=1000, cart_value=1200):
        monkeypatch.setattr(ChatBotConversation, "get_promo_code_policy", lambda self, promo_code: {
            "promo_code": promo_code, "expiry_date": expiry_date, "minimum_cart_value": minimum_cart_value})
        monkeypatch.setattr(ChatBotConversation, "get_cart_value", lambda self: cart_value)

    return set_backend


def ask_about_a_promo_code_error(chat):
    replies = chat.send("I'm getting an error while applying promo code")

    assert replies == ["Could you please share the promo code ?"]
    state = chat.state()
    assert state["primary_focus_intent"] == "PROMO_CODE_ERRORS"
    assert state["promo_code_errors"]["status"] == "COLLECTING_SLOTS"


def assert_promo_check_finished(state, promo_code, result_message):
    assert state["promo_code_errors"]["status"] == "COMPLETED"
    assert state["promo_code_errors"]["promo_code"] == promo_code
    assert state["promo_code_errors"]["result_message"] == result_message
    assert "PROMO_CODE_ERRORS" not in state["active_intents"]


def test_valid_promo_code_is_checked_after_the_code_is_given(chat, promo_backend):
    promo_backend(expiry_date="2099-12-31")
    ask_about_a_promo_code_error(chat)

    replies = chat.send("The promo code is SUMMER20")

    result = "Your code SUMMER20 is valid and can be applied to your cart"
    assert replies == ["I'm checking with the backend ...", result]
    assert_promo_check_finished(chat.state(), "SUMMER20", result)


def test_expired_promo_code_is_reported_with_its_expiry_date(chat, promo_backend):
    promo_backend(expiry_date="2025-12-31")
    ask_about_a_promo_code_error(chat)

    replies = chat.send("The promo code is NEWYEAR25")

    result = "Your code NEWYEAR25 expired on 2025-12-31."
    assert replies == ["I'm checking with the backend ...", result]
    assert_promo_check_finished(chat.state(), "NEWYEAR25", result)


def test_unknown_promo_code_is_reported_as_invalid(chat):
    # Uses the mock backend as it is: it doesn't know FAKE99, and that lookup doesn't depend on the date
    ask_about_a_promo_code_error(chat)

    replies = chat.send("The promo code is FAKE99")

    result = "Your code FAKE99 is not a valid promo code. Please check the code and try again."
    assert replies == ["I'm checking with the backend ...", result]
    assert_promo_check_finished(chat.state(), "FAKE99", result)


def test_cart_value_below_the_minimum_says_how_much_more_to_add(chat, promo_backend):
    promo_backend(expiry_date="2099-12-31", minimum_cart_value=1500, cart_value=1200)
    ask_about_a_promo_code_error(chat)

    replies = chat.send("The promo code is WINTER10")

    result = "Your cart value is lower than the promo code policy. Please add 300 rupees worth of more items."
    assert replies == ["I'm checking with the backend ...", result]
    assert_promo_check_finished(chat.state(), "WINTER10", result)
